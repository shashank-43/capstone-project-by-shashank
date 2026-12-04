"""Part B, Stage 2a: cancellation-risk framing, leakage evidence, logistic
regression and the five-approach stratified cross-validation comparison.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partB_cancel_stage1.py

Protocol: the test split is used only for the reporting figures requested in
tasks 9–11 (framing, leakage demonstration, logistic metrics). Every choice
between approaches comes from stratified 5-fold CV on the training split with
one fixed ``StratifiedKFold(shuffle=True, random_state=42)`` object shared by
all five approaches. The cost threshold and SHAP analysis come later, in
``scripts/partB_cancel_stage2.py``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.features import (
    CANCEL_LEAKAGE_REGISTER,
    CANCEL_TARGET,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    build_features,
    make_pipeline,
    make_preprocessor,
)

FN_COST = 120  # INR: a missed cancellation wastes a rider dispatch.
FP_COST = 15  # INR: a false alarm costs one proactive confirmation call.


def md(frame: pd.DataFrame, floatfmt: str = "{:.6f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            cells.append(
                floatfmt.format(float(value))
                if isinstance(value, (float, np.floating))
                else str(value)
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def confusion_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    """Library metrics at a fixed threshold, with hand-checks from the cells."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    library = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    hand_precision = tp / (tp + fp) if (tp + fp) else 0.0
    hand_recall = tp / (tp + fn) if (tp + fn) else 0.0
    hand_denom = hand_precision + hand_recall
    hand_f1 = 2 * hand_precision * hand_recall / hand_denom if hand_denom else 0.0
    hand = {"precision": hand_precision, "recall": hand_recall, "f1": hand_f1}
    for key in library:
        assert abs(library[key] - hand[key]) < 1e-12, (key, library[key], hand[key])
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        **library,
        **{f"hand_{k}": v for k, v in hand.items()},
    }


# --------------------------------------------------------------------------- #
# Shared setup
# --------------------------------------------------------------------------- #
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train = train[CANCEL_TARGET].astype(int)
y_test = test[CANCEL_TARGET].astype(int)
freq_counts = train["restaurant_id"].value_counts().to_dict()
X_train, X_test = train, test

n_pos_train, n_neg_train = int(y_train.sum()), int((y_train == 0).sum())
ratio = n_neg_train / n_pos_train
weights = {
    0: len(y_train) / (2 * n_neg_train),
    1: len(y_train) / (2 * n_pos_train),
}

heading("9. FRAMING AND IMBALANCE")
print(f"train rows {len(train)}: cancelled={n_pos_train} ({y_train.mean():.6f}), "
      f"completed={n_neg_train} ({(y_train == 0).mean():.6f})")
print(f"test  rows {len(test)}: cancelled={int(y_test.sum())} ({y_test.mean():.6f}), "
      f"completed={int((y_test == 0).mean())} ({(y_test == 0).mean():.6f})")
dummy = DummyClassifier(strategy="constant", constant=0).fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
dummy_accuracy = float(accuracy_score(y_test, dummy_pred))
print(f"'never cancelled' dummy test accuracy: {dummy_accuracy:.6f} "
      f"(= {int((y_test == 0).sum())}/{len(y_test)})")
no_skill_prob = np.full(len(y_test), float(y_train.mean()))
no_skill_ap = float(average_precision_score(y_test, no_skill_prob))
print(f"no-skill PR-AUC (constant probability {y_train.mean():.6f}): "
      f"{no_skill_ap:.6f} = test positive rate ({y_test.mean():.6f})")
print(f"business costs: FN={FN_COST} INR, FP={FP_COST} INR; "
      f"FN is {FN_COST / FP_COST:.0f}x more expensive")
print("accuracy is misleading because predicting the majority class needs no "
      "learning; ROC-AUC is diluted by the large negative class, while PR-AUC "
      "focuses on the rare cancelled class we actually pay to catch.")

# --------------------------------------------------------------------------- #
heading("10. LEAKAGE AUDIT WITH EVIDENCE (TEST ROC-AUC IS REPORTING ONLY)")


def make_leaky_preprocessor() -> ColumnTransformer:
    """Same encoding as the leak-free pipeline plus the two post-outcome columns."""
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore", drop="first", sparse_output=False
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            (
                "num",
                numeric,
                NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"],
            ),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


leaky_pipe = Pipeline(
    [
        (
            "features",
            FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}),
        ),
        ("prep", make_leaky_preprocessor()),
        ("model", LogisticRegression(max_iter=2000, random_state=SEED)),
    ]
).fit(X_train, y_train)
leaky_prob = leaky_pipe.predict_proba(X_test)[:, 1]
leaky_auc = float(roc_auc_score(y_test, leaky_prob))
leaky_ap = float(average_precision_score(y_test, leaky_prob))
print(f"logistic + refund_issued + delivery_time_min: test ROC-AUC "
      f"{leaky_auc:.6f}, PR-AUC {leaky_ap:.6f} (reporting figure only)")
print("both columns are created after the outcome: refund_issued is set only "
      "after a cancellation and delivery_time_min is observed only after "
      "delivery. They cannot exist when the risk score is needed, so a model "
      "using them is useless in production no matter how high its AUC.")

print("\ncancellation leakage register (available at order time?, decision, reason):")
register_rows = []
for column, (available, decision, reason) in CANCEL_LEAKAGE_REGISTER.items():
    register_rows.append(
        {"column": column, "available_at_order_time": available,
         "decision": decision, "reason": reason}
    )
print(md(pd.DataFrame(register_rows)))
print("prep_time_min and rider_load stay in the feature set: both are known "
      "at dispatch. The two post-outcome columns are removed for every model "
      "from here on.")

# --------------------------------------------------------------------------- #
heading("11. LOGISTIC REGRESSION: DEFAULT AND CLASS WEIGHTS (TEST METRICS)")
print(f"balanced weights from inverse class frequency: "
      f"{{0: {weights[0]:.6f}, 1: {weights[1]:.6f}}}, "
      f"ratio w1/w0 = {weights[1] / weights[0]:.6f} = n0/n1 = {ratio:.6f}")

logistic_rows = []
five_row_frames = {}
for name, class_weight in [("default", None), ("class_weight_balanced", "balanced")]:
    pipe = make_pipeline(
        LogisticRegression(max_iter=2000, class_weight=class_weight, random_state=SEED),
        freq_counts,
        drop_first=True,
    ).fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    metrics = confusion_metrics(y_test, prob)
    metrics.update(
        approach=name,
        roc_auc=float(roc_auc_score(y_test, prob)),
        pr_auc=float(average_precision_score(y_test, prob)),
    )
    logistic_rows.append(metrics)
    print(f"\n{name}: confusion at 0.5 -> "
          f"TP {metrics['tp']}, FP {metrics['fp']}, FN {metrics['fn']}, "
          f"TN {metrics['tn']}")
    print(f"  precision {metrics['precision']:.6f} | recall {metrics['recall']:.6f} "
          f"| F1 {metrics['f1']:.6f} | ROC-AUC {metrics['roc_auc']:.6f} "
          f"| PR-AUC {metrics['pr_auc']:.6f}")
    print(f"  hand check: precision {metrics['hand_precision']:.6f}, "
          f"recall {metrics['hand_recall']:.6f}, F1 {metrics['hand_f1']:.6f} "
          f"— all match the library values within 1e-12")
    five = X_test.head(5)[["order_id"]].copy()
    five["p_cancelled"] = prob[:5]
    five["predicted_class"] = (prob[:5] >= 0.5).astype(int)
    five["actual_cancelled"] = y_test.to_numpy()[:5]
    five_row_frames[name] = five
    print(f"\nfive test orders — {name} (class is p >= 0.5):")
    print(md(five))

print("\nsummary table (test figures; reporting only — no approach is chosen here):")
summary = pd.DataFrame(logistic_rows)[
    ["approach", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "roc_auc", "pr_auc"]
]
print(md(summary))

# --------------------------------------------------------------------------- #
heading("12. FIVE-APPROACH STRATIFIED 5-FOLD CV (TRAINING SPLIT ONLY)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
print(f"one shared StratifiedKFold(n_splits=5, shuffle=True, random_state={SEED}) "
      "for every approach; validation/test rows are never resampled")
print(f"XGBoost scale_pos_weight = n0/n1 = {n_neg_train}/{n_pos_train} = {ratio:.6f}")

smote_pipe = ImbPipeline(
    [
        (
            "features",
            FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}),
        ),
        ("prep", make_preprocessor(drop_first=True)),
        ("smote", SMOTE(random_state=SEED)),
        ("model", LogisticRegression(max_iter=2000, random_state=SEED)),
    ]
)
approaches = {
    "logistic_default": make_pipeline(
        LogisticRegression(max_iter=2000, random_state=SEED), freq_counts, drop_first=True
    ),
    "logistic_balanced": make_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        freq_counts,
        drop_first=True,
    ),
    "logistic_smote_inside_fold": smote_pipe,
    "random_forest_balanced": make_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        freq_counts,
    ),
    "xgboost_scale_pos_weight": make_pipeline(
        XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            scale_pos_weight=ratio,
            random_state=SEED,
            n_jobs=-1,
        ),
        freq_counts,
    ),
}

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}
cv_splits = list(cv.split(X_train, y_train))
fold_sizes = [len(train_idx) for train_idx, _ in cv_splits]
print(f"{len(cv_splits)} folds, training rows per fold: {fold_sizes}")
cv_rows = []
fold_rows = []
for name, estimator in approaches.items():
    scores = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv_splits,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    row = {"approach": name}
    for metric in scoring:
        row[f"{metric}_mean"] = float(np.mean(scores[f"test_{metric}"]))
        row[f"{metric}_std"] = float(np.std(scores[f"test_{metric}"]))
    row["folds"] = len(scores["test_pr_auc"])
    cv_rows.append(row)
    for fold, pr_auc in enumerate(scores["test_pr_auc"], start=1):
        fold_rows.append(
            {
                "approach": name,
                "fold": fold,
                "n_train": fold_sizes[fold - 1],
                "precision": float(scores["test_precision"][fold - 1]),
                "recall": float(scores["test_recall"][fold - 1]),
                "f1": float(scores["test_f1"][fold - 1]),
                "pr_auc": float(pr_auc),
                "roc_auc": float(scores["test_roc_auc"][fold - 1]),
            }
        )
    print(f"[cv] {name:<28} PR-AUC {row['pr_auc_mean']:.6f} "
          f"+/- {row['pr_auc_std']:.6f}")

cv_table = pd.DataFrame(cv_rows).sort_values("pr_auc_mean", ascending=False)
print("\nmean CV metrics (five metrics + fold std of PR-AUC):")
print(
    md(
        cv_table[
            [
                "approach",
                "precision_mean",
                "recall_mean",
                "f1_mean",
                "pr_auc_mean",
                "pr_auc_std",
                "roc_auc_mean",
            ]
        ]
    )
)
best = cv_rows[int(np.argmax([r["pr_auc_mean"] for r in cv_rows]))]
ranked = sorted(cv_rows, key=lambda r: r["pr_auc_mean"], reverse=True)
second = ranked[1]
gap = best["pr_auc_mean"] - second["pr_auc_mean"]
print(f"\nchoice rule: highest mean CV PR-AUC -> {best['approach']} "
      f"({best['pr_auc_mean']:.6f} +/- {best['pr_auc_std']:.6f})")
print(f"runner-up {second['approach']} at {second['pr_auc_mean']:.6f}; "
      f"gap {gap:.6f} vs best fold std {best['pr_auc_std']:.6f} "
      f"-> {'NEAR-TIE (gap < 1 std)' if gap < best['pr_auc_std'] else 'clear gap (>= 1 std)'}")

Path("experiments").mkdir(exist_ok=True)
pd.DataFrame(fold_rows).to_csv(
    "experiments/cancel_cv_folds.csv",
    index=False,
    float_format="%.6f",
)
print(f"\nper-fold metrics saved: experiments/cancel_cv_folds.csv "
      f"({len(fold_rows)} rows)")
print("SMOTE is a step of an imblearn Pipeline: fit_resample runs only on the "
      "training part of each CV fold, never on the validation fold or test split.")
print("\nDone. Part B Stage 2a complete; threshold and SHAP follow in Stage 2b.")
