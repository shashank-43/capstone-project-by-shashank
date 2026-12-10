"""Human-oversight policy bands for the served cancellation model (Part E, unit 6).

Run from the repository root::

    set PYTHONPATH=.
    python mlops/oversight_bands.py

Maps the cancel-risk score into three action bands and prices each band on the
test split as a decision table, in INR per 1,000 orders:

* ``p < 0.59``            no action
* ``0.59 <= p < 0.80``    proactive confirmation message (15 INR, brief's FP cost)
* ``p >= 0.80``           human support call (60 INR, stated assumption)

For each band the script reports the cost of doing nothing (every actual
cancellation in the band at 120 INR) and the cost of applying the band's action
(every order in the band is contacted, at the action's unit cost). The cheaper
column is the defensible choice; where the policy chooses the more expensive
option it is stated with the difference rather than hidden.

The 0.59 edge is the Stage 2b cost-optimal threshold stored in
``models/cancel_threshold.json``; the 0.80 edge is where test precision roughly
doubles, read from the committed OOF sweep so the claim is re-runnable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEST = ROOT / "data" / "test.csv"
MODEL = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
SWEEP = ROOT / "experiments" / "cancel_threshold_sweep.csv"
OUT = ROOT / "experiments" / "partE_oversight_bands.csv"

THRESHOLD = 0.59  # persisted; asserted against file
CALL_COST_INR = 60  # assumption: 4x the automated contact, priced in the report

# (band, lower, upper, applied action, applied unit cost,
#  counterfactual action, counterfactual unit cost).
# The counterfactual is the cheapest contact option considered for that band, so
# every band prices "act" against "do nothing" on the same orders. The upper
# bound is exclusive except for the top band, which is included.
BANDS = [
    ("no_action", 0.0, 0.59, "no action", 0, "proactive confirmation message", 15),
    ("confirmation_message", 0.59, 0.80, "proactive confirmation message", 15,
     "proactive confirmation message", 15),
    ("human_support_call", 0.80, 1.01, "human support call", CALL_COST_INR,
     "human support call", CALL_COST_INR),
]


def sweep_precision(threshold: float) -> float:
    sweep = pd.read_csv(SWEEP)
    hit = sweep.loc[(sweep["threshold"] - threshold).abs() < 1e-9, "precision"]
    assert len(hit) == 1, f"threshold {threshold} not unique in {SWEEP}"
    return float(hit.iloc[0])


def main() -> int:
    df = pd.read_csv(TEST, keep_default_na=False, na_values=[""])
    meta = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(meta["chosen_threshold"])
    fn_cost = float(meta["costs_inr"]["fn"])
    fp_cost = float(meta["costs_inr"]["fp"])
    assert abs(threshold - THRESHOLD) < 1e-9, (threshold, THRESHOLD)
    assert abs(fp_cost - BANDS[1][4]) < 1e-9, (fp_cost, BANDS[1][4])

    pipe = joblib.load(MODEL)
    proba = pipe.predict_proba(df)[:, 1]
    y = df["cancelled"].astype(int).to_numpy()
    n = len(df)
    flagged = int((proba >= threshold).sum())

    # The band totals must reproduce the flag count the output gate reports.
    expected_flags = int(meta["test_at_chosen"]["tp"] + meta["test_at_chosen"]["fp"])
    assert flagged == expected_flags, (flagged, expected_flags)

    rows = []
    for band, lower, upper, action, unit_cost, alt_action, alt_cost in BANDS:
        mask = proba >= lower if upper > 1.0 else (proba >= lower) & (proba < upper)
        count = int(mask.sum())
        positives = int(y[mask].sum())
        per_1000 = count / n * 1000
        rate = float(y[mask].mean()) if count else float("nan")
        # Doing nothing: pay for every cancellation that actually happens.
        cost_no_action = positives / n * 1000 * fn_cost
        # Acting: contact every order in the band at the action's unit cost.
        cost_action = per_1000 * alt_cost
        rows.append(
            {
                "band": band,
                "probability_range": f"[{lower:.2f}, {upper:.2f})",
                "action": action,
                "unit_cost_inr": float(unit_cost),
                "counterfactual_action": alt_action,
                "counterfactual_unit_cost_inr": float(alt_cost),
                "orders": count,
                "orders_per_1000": per_1000,
                "actual_cancellations": positives,
                "observed_cancel_rate": rate,
                "cost_if_no_action_per_1000_inr": cost_no_action,
                "cost_if_action_per_1000_inr": cost_action,
                "action_minus_no_action_per_1000_inr": cost_action - cost_no_action,
                "cheaper_option": "no action" if cost_no_action <= cost_action else "action",
                "break_even_unit_cost_inr": rate * fn_cost,
                "threshold": threshold,
                "fn_cost_inr": fn_cost,
            }
        )

    out = pd.DataFrame(rows)
    band_total = int(out.loc[out["band"] != "no_action", "orders"].sum())
    assert band_total == flagged, (band_total, flagged)
    assert int(out["orders"].sum()) == n, (int(out["orders"].sum()), n)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    precision_at_threshold = sweep_precision(threshold)
    precision_at_call_edge = sweep_precision(0.80)

    print("=== human-oversight bands (cancel-risk, test split) ===")
    print(f"model: {MODEL}")
    print(f"no-action edge: {threshold}  <- models/cancel_threshold.json")
    print(f"call edge: 0.80  OOF precision {precision_at_threshold:.6f} -> {precision_at_call_edge:.6f}")
    print(f"fn_cost_inr: {fn_cost:.0f}  fp_cost_inr: {fp_cost:.0f}  call_cost_inr (assumption): {CALL_COST_INR:.0f}")
    print(f"test_rows: {n}  positives: {int(y.sum())}  flagged_at_threshold: {flagged}")
    with pd.option_context("display.width", 240, "display.max_columns", None):
        cols = [
            "band",
            "probability_range",
            "action",
            "counterfactual_action",
            "counterfactual_unit_cost_inr",
            "orders",
            "orders_per_1000",
            "actual_cancellations",
            "observed_cancel_rate",
            "cost_if_no_action_per_1000_inr",
            "cost_if_action_per_1000_inr",
            "cheaper_option",
            "break_even_unit_cost_inr",
        ]
        print(out[cols].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print()
    print("checks:")
    print(f"  band totals equal flagged_at_threshold: {band_total} == {flagged}")
    print(f"  band totals equal test rows: {int(out['orders'].sum())} == {n}")
    print()
    print("decision reading:")
    for _, r in out.iterrows():
        diff = r["action_minus_no_action_per_1000_inr"]
        verdict = "action cheaper" if diff < 0 else "no action cheaper"
        print(f"  {r['band']:<22} {verdict:<16} by {abs(diff):,.2f} INR per 1,000 "
              f"(break-even unit cost {r['break_even_unit_cost_inr']:,.2f} INR)")
    print()
    top = out.iloc[-1]
    print("top-band economics (reported, not hidden):")
    print(f"  observed cancel rate: {top['observed_cancel_rate']:.6f}")
    print(f"  max call cost that breaks even: {top['break_even_unit_cost_inr']:,.2f} INR")
    print(f"  fn value needed at {CALL_COST_INR:.0f} INR per call: "
          f"{CALL_COST_INR / top['observed_cancel_rate']:,.2f} INR")
    print(f"  extra spend at {CALL_COST_INR:.0f} INR per call: "
          f"{top['action_minus_no_action_per_1000_inr']:,.2f} INR per 1,000 orders")
    print()
    print("interpretation_note: below 0.59 the Stage 2b sweep is cost-optimal, so the")
    print("contact would cost more than the cancellations it prevents; the call band")
    print("is a deliberate policy choice whose economics depend on the value of a")
    print("prevented cancellation and on service-recovery value not priced here.")
    print(f"\nwrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
