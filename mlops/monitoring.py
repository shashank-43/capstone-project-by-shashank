"""Monitoring snapshot for the served prediction API (Part E, unit 4).

Run from the repository root::

    set PYTHONPATH=.
    python mlops/monitoring.py

The script sends 200 simulated prediction requests through FastAPI's
``TestClient`` (context-manager form so startup really loads the joblib
artefacts). It reports:

- a counter: total predictions and total errors observed by the service;
- a gauge: share of the last 100 cancel-risk predictions that were flagged;
- a latency distribution: P50 / P95 / P99 in milliseconds.

It also confirms that structured JSONL prediction logs were written to
``logs/predictions.jsonl``. The log records only timestamp, model version,
endpoint, prediction, confidence and latency_ms -- never the raw request body,
PII or secrets.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import LOG_PATH, app  # noqa: E402

TEST_CSV = ROOT / "data" / "test.csv"
N_REQUESTS = 200
WINDOW = 100


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile on a sorted list (1-based rank)."""
    if not sorted_values:
        raise ValueError("percentile of empty list")
    rank = max(1, math.ceil(p / 100.0 * len(sorted_values)))
    return float(sorted_values[min(rank, len(sorted_values)) - 1])


def payload_from_row(row: pd.Series) -> dict:
    return {
        "restaurant_id": int(row["restaurant_id"]),
        "order_ts": str(row["order_ts"]),
        "city": str(row["city"]),
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "prep_time_min": float(row["prep_time_min"]),
        "rider_load": float(row["rider_load"]),
        "weather": str(row["weather"]),
        "payment_mode": str(row["payment_mode"]),
        "promo_used": int(row["promo_used"]),
    }


def main() -> int:
    test = pd.read_csv(TEST_CSV, keep_default_na=False, na_values=[""])
    usable = test.dropna(subset=["distance_km", "prep_time_min", "rider_load", "weather"])
    if len(usable) < N_REQUESTS:
        raise SystemExit(f"need {N_REQUESTS} usable rows, found {len(usable)}")
    rows = usable.head(N_REQUESTS)

    # Count existing log lines so we can prove this run appended records.
    before_lines = 0
    if LOG_PATH.exists():
        before_lines = sum(1 for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip())

    latencies_ms: list[float] = []
    status_counts: dict[int, int] = {}

    with TestClient(app) as client:
        for _, row in rows.iterrows():
            payload = payload_from_row(row)
            started = time.perf_counter()
            response = client.post("/predict/cancel-risk", json=payload)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
            status_counts[response.status_code] = status_counts.get(response.status_code, 0) + 1
            assert response.status_code == 200, response.text

        metrics = app.state.metrics.snapshot()

    ordered = sorted(latencies_ms)
    p50 = percentile(ordered, 50)
    p95 = percentile(ordered, 95)
    p99 = percentile(ordered, 99)

    after_lines = sum(1 for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip())
    new_lines = after_lines - before_lines

    # The gauge is defined over the last 100 cancel-risk predictions.
    window = metrics["cancel_flag_gauge"]
    assert window["observations_in_window"] == WINDOW
    assert window["window_size"] == WINDOW

    print("=== monitoring snapshot (simulated /predict/cancel-risk requests) ===")
    print(f"requests_sent: {N_REQUESTS}")
    print(f"status_counts: {status_counts}")
    print(f"counter.total_predictions: {metrics['total_predictions']}")
    print(f"counter.total_errors: {metrics['total_errors']}")
    print(
        "gauge.cancel_flag_last_100: "
        f"{window['flagged_in_window']}/{window['observations_in_window']} "
        f"= {window['share_flagged_last_100']:.6f}"
    )
    print(f"latency_ms.count: {len(ordered)}")
    print(f"latency_ms.p50: {p50:.3f}")
    print(f"latency_ms.p95: {p95:.3f}")
    print(f"latency_ms.p99: {p99:.3f}")
    print(f"latency_ms.min: {ordered[0]:.3f}")
    print(f"latency_ms.max: {ordered[-1]:.3f}")
    print(f"log_path: {LOG_PATH}")
    print(f"log_lines_before: {before_lines}")
    print(f"log_lines_after: {after_lines}")
    print(f"log_lines_added: {new_lines}")
    print(
        "p99_note: P99 matters more than the average because it shows the worst "
        "tail latency real users hit; an acceptable average can hide a small but "
        "painful share of slow requests that break user trust or SLOs."
    )

    # Show the last 3 log records as a quick sanity check (no raw bodies).
    tail = [json.loads(line) for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()][-3:]
    print("log_tail_keys: " + ",".join(tail[0].keys()))
    for rec in tail:
        print("log_tail_row: " + json.dumps(rec, ensure_ascii=False))

    assert new_lines == N_REQUESTS, (new_lines, N_REQUESTS)
    assert metrics["total_errors"] == 0
    assert metrics["total_predictions"] >= N_REQUESTS
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
