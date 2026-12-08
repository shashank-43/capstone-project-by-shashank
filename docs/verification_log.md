# Verification log

All commands are run from the repository root on Windows 11 (PowerShell), CPU only, with
Python 3.12.10 in the virtual environment whose exact package pins are in
`requirements.txt`. Docker is **not installed**; the Docker section is completed by
reading the committed `Dockerfile` (the brief's accepted fallback) and says so
explicitly. Sections are appended as each Part E unit is finished.

## 1. API checks — `tests/api_checks.py` (Part E, unit 1)

```
set PYTHONPATH=.
python tests/api_checks.py
```

Output (`Loading weights` progress bars printed by `transformers` while the lazily
cached Qwen guard model loads are omitted; the substantive lines are verbatim):

```
test rows with no missing model input: 2114; using the first 5
persisted cancel threshold: 0.59
OK: 59 API checks passed (tolerance 1e-09).
```

Exit code 0. The 59 assertions cover:

- `GET /`, `GET /health`, `GET /info` return 200, the health body is exactly
  `{"status": "ok"}` and `/info` reports the same persisted threshold the service uses;
- for five `data/test.csv` rows with no missing value in any model-used column, the API
  `eta_minutes` and `cancel_probability` equal the offline joblib pipeline output within
  `1e-9` (training-serving skew check);
- the response `flag` equals `probability >= 0.59`, the persisted threshold;
- `items = 0` returns 422 and a smuggled post-outcome field (`cancelled`) also returns 422;
- a prompt-injection request to `/support/ask` is refused with the blocked response and no
  sources, and a far-domain out-of-scope question is refused by the similarity threshold
  with no sources.

`TestClient` is used as a context manager (`with TestClient(app) as client:`), so the
FastAPI startup event really loads the two joblib pipelines from `models/`.

## 2. Release gates — `mlops/pipeline_gates.py` (Part E, unit 2)

### Passing run

```
set PYTHONPATH=.
python mlops/pipeline_gates.py
```

```
train: data/train.csv (9568 rows)
test:  data/test.csv (2392 rows)
eta pipeline:    models/eta_pipeline.joblib
cancel pipeline: models/cancel_pipeline.joblib
cancel threshold: 0.59
--- gate: data quality ---
  rows: 9568
  minority_share: 0.06542642140468227
  design_matrix_shape: (9568, 33)
  PASS
--- gate: model quality ---
  eta_test_rmse: 4.910342462964368
  baseline_test_rmse: 14.749624085190185
  eta_improvement: 0.667086941700789
  cancel_pr_auc: 0.3268594718463526
  positive_rate: 0.06542642140468227
  PASS
--- gate: output contract ---
  labels: <2392 values>
  flagged: 428
  PASS
RELEASE APPROVED: all 3 gates passed.
```

Exit code 0.

### Deliberately failing run

A copy of `data/train.csv` with one raw model input made constant (`promo_used = 0`):

```
python mlops/pipeline_gates.py --train <temp>/train_constant_promo.csv
```

```
--- gate: data quality ---
  rows: 9568
  minority_share: 0.06542642140468227
  design_matrix_shape: (9568, 33)
  FAIL: constant model input(s): ['promo_used']
  FAIL
--- gate: model quality ---
  eta_test_rmse: 4.910342462964368
  baseline_test_rmse: 14.749624085190185
  eta_improvement: 0.667086941700789
  cancel_pr_auc: 0.3268594718463526
  positive_rate: 0.06542642140468227
  PASS
--- gate: output contract ---
  labels: <2392 values>
  flagged: 428
  PASS
RELEASE BLOCKED: 1 of 3 gates failed.
```

Exit code 1. The model and output gates still pass because the fitted pipelines are
loaded from disk and evaluated on the unchanged test split; the failing input is a
training-data defect, so only the data-quality gate is expected to catch it. This is the
behaviour a gate should have: it names the defect and blocks the release without
pretending the model changed.

The 5% minority floor is a configurable release policy, not a statistical law: a naturally
rare event would fail it, so `--min-minority-share` exists to lower it only with a written
risk acceptance. Here cancellations are 6.54% of training rows.
