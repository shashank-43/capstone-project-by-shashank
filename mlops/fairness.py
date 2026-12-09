"""Fairness audit for the served cancellation model (Part E, unit 6).

Run from the repository root::

    set PYTHONPATH=.
    python mlops/fairness.py

Evaluates the saved cancel pipeline on ``data/test.csv`` at the persisted
threshold (0.59). Reports per-city selection rate, TPR, FPR, precision, and the
group-fairness gaps (demographic parity difference, equal-opportunity
difference, selection ratio). Also prints per-city confusion counts so the
small-positive-rate context is visible.

This is a descriptive audit, not a fairness certificate: the test split has
only 157 cancelled orders total, so per-city rates are noisy.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST = ROOT / "data" / "test.csv"
MODEL = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
OUT = ROOT / "experiments" / "partE_fairness.csv"

THRESHOLD = 0.59  # persisted; asserted against file


def load_test() -> pd.DataFrame:
    return pd.read_csv(TEST, keep_default_na=False, na_values=[""])


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def main() -> int:
    df = load_test()
    meta = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(meta["chosen_threshold"])
    assert abs(threshold - THRESHOLD) < 1e-9, (threshold, THRESHOLD)

    pipe = joblib.load(MODEL)
    proba = pipe.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)
    y = df["cancelled"].astype(int).to_numpy()
    city = df["city"].astype(str)

    rows = []
    for c in sorted(city.unique()):
        mask = (city == c).to_numpy()
        yt = y[mask]
        yp = pred[mask]
        n = int(mask.sum())
        positives = int((yt == 1).sum())
        negatives = int((yt == 0).sum())
        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        selection_rate = safe_div(tp + fp, n)
        tpr = safe_div(tp, tp + fn)  # recall / equal opportunity
        fpr = safe_div(fp, fp + tn)
        precision = safe_div(tp, tp + fp)
        rows.append(
            {
                "city": c,
                "n": n,
                "actual_positives": positives,
                "actual_negatives": negatives,
                "predicted_positive": int((yp == 1).sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "selection_rate": selection_rate,
                "tpr_recall": tpr,
                "fpr": fpr,
                "precision": precision,
            }
        )

    out = pd.DataFrame(rows)
    max_sel = out["selection_rate"].max()
    min_sel = out["selection_rate"].min()
    max_tpr = out["tpr_recall"].max()
    min_tpr = out["tpr_recall"].min()
    demographic_parity_difference = float(max_sel - min_sel)
    equal_opportunity_difference = float(max_tpr - min_tpr)
    selection_ratio = float(min_sel / max_sel) if max_sel > 0 else float("nan")
    out["demographic_parity_difference"] = demographic_parity_difference
    out["equal_opportunity_difference"] = equal_opportunity_difference
    out["selection_ratio"] = selection_ratio
    out["selection_ratio_below_0_80"] = selection_ratio < 0.80
    out["threshold"] = threshold

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print("=== fairness audit (cancel-risk, test split) ===")
    print(f"model: {MODEL}")
    print(f"threshold: {threshold}")
    print(f"test_rows: {len(df)}  positives: {int(y.sum())}  negatives: {int((y==0).sum())}")
    with pd.option_context('display.width', 220, 'display.max_columns', None, 'display.max_rows', None):
        cols = ["city","n","actual_positives","predicted_positive","tp","fp","fn","tn","selection_rate","tpr_recall","fpr","precision"]
        print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print()
    print(f"demographic_parity_difference (max-min selection rate): {demographic_parity_difference:.6f}")
    print(f"equal_opportunity_difference (max-min TPR): {equal_opportunity_difference:.6f}")
    print(f"selection_ratio (min/max selection rate): {selection_ratio:.6f}")
    print(f"selection_ratio_below_0_80: {selection_ratio < 0.80}")
    print()
    print("interpretation_note: Small per-city positive counts make TPR/FPR unstable;")
    print("a difference here is a signal to monitor, not proof of unfair treatment.")
    print("mitigation_example: calibrate per-city thresholds or retrain with a fairness")
    print("constraint; trade-off: equalising one rate can worsen another (e.g. FPR) or")
    print("reduce overall cost performance at the chosen business threshold.")
    print(f"\nwrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
