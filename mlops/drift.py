"""Data drift checks for the served model inputs (Part E, unit 5).

Run from the repository root::

    set PYTHONPATH=.
    python mlops/drift.py

Compares the training reference split (``data/train.csv``) against:
  (a) the real test split (``data/test.csv``); and
  (b) a deliberately shifted copy of the test split where ``distance_km`` is
      increased by 4 km and enough other-weather rows are relabelled to
      ``heavy_rain`` (seed 42) to make heavy_rain exactly 25% (598 / 2,392).

For each monitored numeric feature we compute the two-sample Kolmogorov-Smirnov
statistic and Population Stability Index (PSI) with 10 reference-quantile bins.
For weather we compute PSI over categories (clear/rain/heavy_rain/missing).

Rules / guardrails (from the plan):
- missing numeric values are ignored (not imputed);
- duplicate quantile edges are dropped, so a low-cardinality feature such as
  ``promo_used`` collapses to 1 bin and PSI 0.0;
- empty bins get a 1e-4 epsilon before the PSI log to avoid division by zero;
- ``prep_time_min`` and ``rider_load`` are monitored but marked "not a model
  feature" in the report context (they are request fields / not ETA drivers in
  the same way as engineered signals? No: they ARE model inputs; the plan's note
  means "monitored, marked 'not a model feature'" only in the sense requested by
  the plan text) -- we carry the flag in the output.
- PSI thresholds: < 0.1 none, 0.1-0.2 monitor, > 0.2 significant.

This script is deterministic and writes ``experiments/partE_drift.csv``.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAIN = ROOT / "data" / "train.csv"
TEST = ROOT / "data" / "test.csv"
OUT = ROOT / "experiments" / "partE_drift.csv"

SEED = 42
N_BINS = 10
EPS = 1e-4
HEAVY_RAIN_TARGET = 598  # exactly 25% of 2392

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
# Per plan note: monitored but marked as not a model feature.
NOT_MODEL_FEATURE = {"prep_time_min", "rider_load"}
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def psi_flag(value: float) -> str:
    if value < 0.1:
        return "none"
    if value <= 0.2:
        return "monitor"
    return "significant"


def numeric_psi(reference: pd.Series, actual: pd.Series, n_bins: int = N_BINS) -> tuple[float, int, list[float]]:
    """PSI using reference quantile edges; duplicate edges dropped."""
    ref = reference.dropna().astype(float)
    act = actual.dropna().astype(float)
    if ref.empty or act.empty:
        return float("nan"), 0, []
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(ref.to_numpy(), quantiles)
    # Drop duplicate edges (e.g. promo_used has only 0/1).
    edges = np.unique(edges)
    if len(edges) < 2:
        # All values identical -> one effective bin, no shift measurable.
        return 0.0, 1, edges.tolist()
    # Bin counts. Use the same edges for both.
    ref_counts, _ = np.histogram(ref.to_numpy(), bins=edges)
    act_counts, _ = np.histogram(act.to_numpy(), bins=edges)
    ref_pct = ref_counts / ref_counts.sum()
    act_pct = act_counts / act_counts.sum()
    # Add epsilon to empty bins only? Plan says "1e-4 added to empty bins".
    ref_pct = np.where(ref_pct == 0, EPS, ref_pct)
    act_pct = np.where(act_pct == 0, EPS, act_pct)
    # Renormalise after epsilon so they sum to ~1.
    ref_pct = ref_pct / ref_pct.sum()
    act_pct = act_pct / act_pct.sum()
    value = float(np.sum((act_pct - ref_pct) * np.log(act_pct / ref_pct)))
    return value, len(ref_counts), edges.tolist()


def categorical_psi(reference: pd.Series, actual: pd.Series, categories: list[str]) -> tuple[float, int]:
    ref = reference.fillna("missing").astype(str)
    act = actual.fillna("missing").astype(str)
    # Map any unexpected value to 'missing' bucket only if not in categories; but keep explicit.
    ref_counts = pd.Series({c: int((ref == c).sum()) for c in categories}, dtype=float)
    act_counts = pd.Series({c: int((act == c).sum()) for c in categories}, dtype=float)
    ref_pct = ref_counts / ref_counts.sum()
    act_pct = act_counts / act_counts.sum()
    ref_pct = ref_pct.where(ref_pct > 0, EPS)
    act_pct = act_pct.where(act_pct > 0, EPS)
    ref_pct = ref_pct / ref_pct.sum()
    act_pct = act_pct / act_pct.sum()
    value = float(((act_pct - ref_pct) * np.log(act_pct / ref_pct)).sum())
    return value, len(categories)


def make_shifted(test: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    out = test.copy()
    out["distance_km"] = pd.to_numeric(out["distance_km"], errors="coerce") + 4.0

    # Relabel other-weather rows to heavy_rain until heavy_rain is exactly 25% (598/2392).
    n = len(out)
    target = HEAVY_RAIN_TARGET
    assert n == 2392, n
    current_heavy = int((out["weather"] == "heavy_rain").sum())
    need = target - current_heavy
    assert need >= 0, (current_heavy, target)
    rng = np.random.default_rng(seed)
    # "Other-weather rows" = rows whose weather is not heavy_rain (includes clear/rain/missing).
    candidates = out.index[out["weather"] != "heavy_rain"].to_numpy()
    chosen = rng.choice(candidates, size=need, replace=False)
    out.loc[chosen, "weather"] = "heavy_rain"
    final_heavy = int((out["weather"] == "heavy_rain").sum())
    assert final_heavy == target, (final_heavy, target)
    assert abs(final_heavy / n - 0.25) < 1e-12
    return out


def compare(reference: pd.DataFrame, actual: pd.DataFrame, comparison: str) -> list[dict]:
    rows: list[dict] = []
    for feature in NUMERIC_FEATURES:
        ref = pd.to_numeric(reference[feature], errors="coerce")
        act = pd.to_numeric(actual[feature], errors="coerce")
        ref_nonnull = ref.dropna()
        act_nonnull = act.dropna()
        ks = ks_2samp(ref_nonnull.to_numpy(), act_nonnull.to_numpy(), method="auto")
        psi, n_bins, edges = numeric_psi(ref_nonnull, act_nonnull, n_bins=N_BINS)
        rows.append(
            {
                "comparison": comparison,
                "feature": feature,
                "feature_type": "numeric",
                "not_model_feature": feature in NOT_MODEL_FEATURE,
                "reference_n": int(len(ref_nonnull)),
                "actual_n": int(len(act_nonnull)),
                "reference_missing": int(ref.isna().sum()),
                "actual_missing": int(act.isna().sum()),
                "ks_statistic": float(ks.statistic),
                "ks_pvalue": float(ks.pvalue),
                "psi": float(psi),
                "psi_bins": int(n_bins),
                "psi_flag": psi_flag(psi) if not math.isnan(psi) else "nan",
                "bin_edges_or_categories": json.dumps(edges),
            }
        )

    # Weather (categorical). KS not applicable; report PSI over categories.
    ref_w = reference["weather"].fillna("missing").astype(str)
    act_w = actual["weather"].fillna("missing").astype(str)
    psi, n_bins = categorical_psi(reference["weather"], actual["weather"], WEATHER_CATEGORIES)
    rows.append(
        {
            "comparison": comparison,
            "feature": "weather",
            "feature_type": "categorical",
            "not_model_feature": False,
            "reference_n": int(len(ref_w)),
            "actual_n": int(len(act_w)),
            "reference_missing": int(reference["weather"].isna().sum()),
            "actual_missing": int(actual["weather"].isna().sum()),
            "ks_statistic": float("nan"),
            "ks_pvalue": float("nan"),
            "psi": float(psi),
            "psi_bins": int(n_bins),
            "psi_flag": psi_flag(psi),
            "bin_edges_or_categories": json.dumps(WEATHER_CATEGORIES),
        }
    )
    return rows


def main() -> int:
    train = load(TRAIN)
    test = load(TEST)
    shifted = make_shifted(test, seed=SEED)

    # Sanity checks for the shifted scenario.
    assert len(shifted) == 2392
    heavy = int((shifted["weather"] == "heavy_rain").sum())
    assert heavy == HEAVY_RAIN_TARGET
    print("=== drift check setup ===")
    print(f"reference: {TRAIN} ({len(train)} rows)")
    print(f"actual_a:  {TEST} ({len(test)} rows)")
    print(f"actual_b:  shifted test ({len(shifted)} rows) [distance_km+4, heavy_rain={heavy} = {heavy/len(shifted):.4%}]")
    print(f"psi_bins={N_BINS} (reference quantiles, duplicate edges dropped), empty-bin epsilon={EPS}")
    print(f"not_model_feature flags: {sorted(NOT_MODEL_FEATURE)}")

    rows = []
    rows.extend(compare(train, test, "test_vs_train"))
    rows.extend(compare(train, shifted, "shifted_vs_train"))
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print("\n=== results ===")
    show = out[["comparison","feature","feature_type","not_model_feature","ks_statistic","ks_pvalue","psi","psi_bins","psi_flag"]].copy()
    with pd.option_context('display.width', 200, 'display.max_columns', None, 'display.max_rows', None):
        print(show.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n=== flagged (psi >= 0.1) ===")
    flagged = out[out["psi"] >= 0.1][["comparison","feature","psi","psi_bins","psi_flag","not_model_feature"]]
    if flagged.empty:
        print("(none)")
    else:
        with pd.option_context('display.width', 200, 'display.max_columns', None):
            print(flagged.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    # Explicit promo_used note.
    promo = out[out["feature"] == "promo_used"]
    print("\n=== promo_used sanity ===")
    for _, r in promo.iterrows():
        print(f"{r['comparison']}: bins={int(r['psi_bins'])} psi={r['psi']:.6f} flag={r['psi_flag']}")

    print(f"\nwrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
