"""Release gates for the served models (Part E, unit 2).

Three independent gates are checked against the artefacts that are actually
served, and the script exits non-zero if any of them fails:

1. **Data-quality gate** on ``data/train.csv``:
   - the imputing preprocessor leaves no missing value in the design matrix;
   - the design matrix has exactly the number of columns the served pipeline
     was promoted with (``EXPECTED_FEATURE_COUNT``);
   - ``cancelled`` is a binary 0/1 target;
   - no raw model input is constant across the training set;
   - the minority class is at least 5% of rows.
2. **Model gate**: ETA test RMSE is at least 30% below the train-mean baseline;
   cancellation PR-AUC is at least twice the positive rate; predicted
   probabilities contain no NaN and no value outside [0, 1].
3. **Output gate**: cancel-risk labels are only 0/1 and every ETA prediction is
   positive and finite.

The gates read the saved pipelines from ``models/`` rather than refitting, so a
stale or corrupted artefact fails instead of being silently regenerated. The
test split is used for reporting only: no gate retunes anything.

The 5% minority floor is a *configurable release policy*, not a statistical
law. A genuinely rare event (say a voluntary product cancellation at 0.1%)
would fail it, so the floor can be lowered with a written risk acceptance:
``--min-minority-share 0.001``. For this dataset cancellations are 6.5% of
orders, comfortably above the default.

Usage (from the repository root)::

    set PYTHONPATH=.
    python mlops/pipeline_gates.py
    python mlops/pipeline_gates.py --train <copy with one constant feature>
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent

ETA_MODEL_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"

# Frozen when the current pipelines were promoted. Change this number only when
# a new pipeline is deliberately promoted with a new design matrix.
EXPECTED_FEATURE_COUNT = 33
MIN_ETA_IMPROVEMENT = 0.30
PR_AUC_MULTIPLE = 2.0
MIN_MINORITY_SHARE = 0.05

# Raw columns a client request must carry; derived feature names such as
# ``hour`` and ``restaurant_freq`` are built by ``build_features`` and are not
# supposed to exist in the CSV.
RAW_NUMERIC_INPUTS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
RAW_CATEGORICAL_INPUTS = ["city", "weather", "payment_mode"]
REQUIRED_COLUMNS = ["cancelled", "delivery_time_min", *RAW_NUMERIC_INPUTS, *RAW_CATEGORICAL_INPUTS]


@dataclass
class GateResult:
    name: str
    passed: bool = True
    metrics: dict[str, object] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def fail(self, reason: str) -> None:
        self.passed = False
        self.reasons.append(reason)


def read_split(path: Path) -> pd.DataFrame:
    """Same reader as Part A: text ``NA`` stays missing, empty cells stay missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


# ---------------------------------------------------------------------- gate 1
def data_quality_gate(
    train: pd.DataFrame,
    eta_pipeline,
    min_minority_share: float = MIN_MINORITY_SHARE,
) -> GateResult:
    result = GateResult(name="data quality")
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in train.columns]
    if missing_columns:
        result.fail(f"missing required columns: {missing_columns}")
        return result

    result.metrics["rows"] = int(len(train))

    target = pd.to_numeric(train["cancelled"], errors="coerce")
    if target.isna().any():
        result.fail("'cancelled' contains missing or non-numeric values")
    elif not target.isin([0, 1]).all():
        result.fail("'cancelled' contains values other than 0 and 1")
    elif target.nunique() != 2:
        result.fail("'cancelled' has only one class in the training split")
    else:
        minority_share = float(min(target.mean(), 1.0 - target.mean()))
        result.metrics["minority_share"] = minority_share
        if minority_share < min_minority_share:
            result.fail(
                f"minority share {minority_share:.4f} is below the "
                f"{min_minority_share:.4f} release floor"
            )

    constant = [
        column
        for column in [*RAW_NUMERIC_INPUTS, "city", "weather", "payment_mode"]
        if train[column].nunique(dropna=True) <= 1
    ]
    if constant:
        result.fail(f"constant model input(s): {constant}")

    try:
        features = eta_pipeline.named_steps["features"].transform(train.copy())
        preprocessor = eta_pipeline.named_steps["prep"]
        design = preprocessor.transform(features)
        names = preprocessor.get_feature_names_out()
    except Exception as exc:  # a malformed split must fail the gate, not crash it
        result.fail(f"pipeline could not transform the training split: {type(exc).__name__}: {exc}")
        return result

    result.metrics["design_matrix_shape"] = tuple(int(value) for value in design.shape)
    if np.isnan(np.asarray(design, dtype=float)).any():
        result.fail("design matrix still contains NaN after pipeline imputation")
    if design.shape[1] != EXPECTED_FEATURE_COUNT:
        result.fail(
            f"design matrix has {design.shape[1]} columns, expected "
            f"{EXPECTED_FEATURE_COUNT} from the promoted pipeline"
        )
    if design.shape[1] != len(names):
        result.fail(
            f"design matrix width {design.shape[1]} disagrees with "
            f"{len(names)} fitted feature names"
        )
    return result


# ---------------------------------------------------------------------- gate 2
def model_gate(
    train: pd.DataFrame,
    test: pd.DataFrame,
    eta_pipeline,
    cancel_pipeline,
) -> GateResult:
    result = GateResult(name="model quality")
    missing_columns = [
        column for column in ["delivery_time_min", "cancelled"] if column not in test.columns
    ]
    if missing_columns:
        result.fail(f"test split is missing target columns: {missing_columns}")
        return result

    eta_predictions = np.asarray(eta_pipeline.predict(test), dtype=float)
    rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta_predictions)))
    baseline_mean = float(train["delivery_time_min"].mean())
    baseline_rmse = float(
        np.sqrt(mean_squared_error(test["delivery_time_min"], np.full(len(test), baseline_mean)))
    )
    improvement = 1.0 - rmse / baseline_rmse if baseline_rmse else 0.0
    result.metrics.update(
        {
            "eta_test_rmse": rmse,
            "baseline_test_rmse": baseline_rmse,
            "eta_improvement": improvement,
        }
    )
    if improvement < MIN_ETA_IMPROVEMENT:
        result.fail(
            f"ETA test RMSE {rmse:.4f} is only {improvement:.2%} below baseline "
            f"{baseline_rmse:.4f}; required {MIN_ETA_IMPROVEMENT:.0%}"
        )

    probabilities = np.asarray(cancel_pipeline.predict_proba(test)[:, 1], dtype=float)
    if not np.isfinite(probabilities).all():
        result.fail("cancellation probabilities contain NaN or infinity")
    elif ((probabilities < 0.0) | (probabilities > 1.0)).any():
        result.fail("cancellation probabilities fall outside [0, 1]")
    else:
        pr_auc = float(average_precision_score(test["cancelled"], probabilities))
        positive_rate = float(train["cancelled"].mean())
        result.metrics.update({"cancel_pr_auc": pr_auc, "positive_rate": positive_rate})
        if pr_auc < PR_AUC_MULTIPLE * positive_rate:
            result.fail(
                f"cancellation PR-AUC {pr_auc:.4f} is below "
                f"{PR_AUC_MULTIPLE:.0f} x positive rate ({positive_rate:.4f})"
            )

    result.metrics["predictions"] = {
        "eta": eta_predictions,
        "cancel_probability": probabilities,
    }
    return result


# ---------------------------------------------------------------------- gate 3
def output_gate(model_result: GateResult, threshold: float) -> GateResult:
    result = GateResult(name="output contract")
    predictions = model_result.metrics.get("predictions")
    if not predictions:
        result.fail("no predictions available from the model gate")
        return result

    probabilities = np.asarray(predictions["cancel_probability"], dtype=float)
    eta_predictions = np.asarray(predictions["eta"], dtype=float)
    labels = (probabilities >= threshold).astype(int)
    result.metrics["labels"] = labels.tolist()
    result.metrics["flagged"] = int(labels.sum())

    if not set(np.unique(labels).tolist()).issubset({0, 1}):
        result.fail("cancel-risk labels are not restricted to 0 and 1")
    if not np.isfinite(eta_predictions).all():
        result.fail("ETA predictions contain NaN or infinity")
    elif (eta_predictions <= 0.0).any():
        result.fail("ETA predictions are not all positive")
    if not np.isfinite(probabilities).all():
        result.fail("cancel probabilities are not all finite")
    return result


# ----------------------------------------------------------------------- report
def print_gate(result: GateResult) -> None:
    print(f"--- gate: {result.name} ---")
    for key, value in result.metrics.items():
        if key == "predictions":
            continue
        if isinstance(value, (list, tuple)) and len(value) > 8:
            print(f"  {key}: <{len(value)} values>")
        else:
            print(f"  {key}: {value}")
    for reason in result.reasons:
        print(f"  FAIL: {reason}")
    print(f"  {'PASS' if result.passed else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=TEST_PATH)
    parser.add_argument("--eta-model", type=Path, default=ETA_MODEL_PATH)
    parser.add_argument("--cancel-model", type=Path, default=CANCEL_MODEL_PATH)
    parser.add_argument("--threshold-file", type=Path, default=CANCEL_THRESHOLD_PATH)
    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=MIN_MINORITY_SHARE,
        help="configurable floor; lower it with a written risk acceptance for rare events",
    )
    args = parser.parse_args(argv)

    train = read_split(args.train)
    test = read_split(args.test)
    eta_pipeline = joblib.load(args.eta_model)
    cancel_pipeline = joblib.load(args.cancel_model)
    threshold = float(json.loads(args.threshold_file.read_text(encoding="utf-8"))["chosen_threshold"])

    print(f"train: {args.train} ({len(train)} rows)")
    print(f"test:  {args.test} ({len(test)} rows)")
    print(f"eta pipeline:    {args.eta_model}")
    print(f"cancel pipeline: {args.cancel_model}")
    print(f"cancel threshold: {threshold}")

    data_result = data_quality_gate(train, eta_pipeline, args.min_minority_share)
    model_result = model_gate(train, test, eta_pipeline, cancel_pipeline)
    output_result = output_gate(model_result, threshold)

    for result in (data_result, model_result, output_result):
        print_gate(result)

    failures = [result for result in (data_result, model_result, output_result) if not result.passed]
    if failures:
        print(f"RELEASE BLOCKED: {len(failures)} of 3 gates failed.")
        return 1
    print("RELEASE APPROVED: all 3 gates passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
