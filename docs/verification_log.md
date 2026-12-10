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


## 3. Monitoring + structured logging — `mlops/monitoring.py` (Part E, unit 4)

```
set PYTHONPATH=.
python mlops/monitoring.py
```

Output:

```
=== monitoring snapshot (simulated /predict/cancel-risk requests) ===
requests_sent: 200
status_counts: {200: 200}
counter.total_predictions: 200
counter.total_errors: 0
gauge.cancel_flag_last_100: 18/100 = 0.180000
latency_ms.count: 200
latency_ms.p50: 11.574
latency_ms.p95: 12.388
latency_ms.p99: 13.784
latency_ms.min: 10.916
latency_ms.max: 63.048
log_path: C:\Users\aryou\OneDrive\Desktop\CAP STONE PROJECT\logs\predictions.jsonl
log_lines_before: 0
log_lines_after: 200
log_lines_added: 200
p99_note: P99 matters more than the average because it shows the worst tail latency real users hit; an acceptable average can hide a small but painful share of slow requests that break user trust or SLOs.
log_tail_keys: timestamp,model_version,endpoint,prediction,confidence,latency_ms
log_tail_row: {"timestamp": "2026-12-09T16:00:32.752405+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.508187, "latency_ms": 8.177}
log_tail_row: {"timestamp": "2026-12-09T16:00:32.765354+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.131315, "latency_ms": 7.782}
log_tail_row: {"timestamp": "2026-12-09T16:00:32.777426+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.139488, "latency_ms": 8.51}
```

Interpretation (one sentence, as required): P99 matters more than the average because it
shows the worst tail latency real users hit; an acceptable average can hide a small but
painful share of slow requests that break user trust or SLOs.

The 200 requests were sent through `fastapi.testclient.TestClient` (context-manager form,
so startup loaded the real joblib artefacts). The in-service counter recorded 200 total
predictions and 0 errors; the gauge recorded 18/100 flagged in the last 100 cancel-risk
predictions (share 0.180000, threshold 0.59).

### 20 sample JSONL prediction log lines

The log is written to `logs/predictions.jsonl` (gitignored). Each line contains only
`timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms` — no
raw request body, no PII, no keys. First 20 lines from this run:

```json
{"timestamp": "2026-12-09T16:00:30.429039+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.156017, "latency_ms": 56.187}
{"timestamp": "2026-12-09T16:00:30.443129+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.724424, "latency_ms": 8.911}
{"timestamp": "2026-12-09T16:00:30.454227+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.121104, "latency_ms": 8.331}
{"timestamp": "2026-12-09T16:00:30.466768+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.034551, "latency_ms": 8.08}
{"timestamp": "2026-12-09T16:00:30.478784+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.917622, "latency_ms": 7.885}
{"timestamp": "2026-12-09T16:00:30.490107+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.340745, "latency_ms": 7.78}
{"timestamp": "2026-12-09T16:00:30.502408+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.455885, "latency_ms": 8.676}
{"timestamp": "2026-12-09T16:00:30.513480+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.181237, "latency_ms": 7.623}
{"timestamp": "2026-12-09T16:00:30.525388+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.447121, "latency_ms": 7.741}
{"timestamp": "2026-12-09T16:00:30.538774+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.128154, "latency_ms": 9.227}
{"timestamp": "2026-12-09T16:00:30.550543+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.627639, "latency_ms": 7.741}
{"timestamp": "2026-12-09T16:00:30.562207+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.133668, "latency_ms": 7.837}
{"timestamp": "2026-12-09T16:00:30.572782+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.198128, "latency_ms": 7.855}
{"timestamp": "2026-12-09T16:00:30.585332+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.413914, "latency_ms": 7.913}
{"timestamp": "2026-12-09T16:00:30.597367+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.135299, "latency_ms": 7.637}
{"timestamp": "2026-12-09T16:00:30.608406+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.337818, "latency_ms": 7.672}
{"timestamp": "2026-12-09T16:00:30.620172+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.079886, "latency_ms": 8.214}
{"timestamp": "2026-12-09T16:00:30.631926+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.653871, "latency_ms": 7.708}
{"timestamp": "2026-12-09T16:00:30.643628+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.695499, "latency_ms": 7.809}
{"timestamp": "2026-12-09T16:00:30.654185+00:00", "model_version": "cancel_pipeline@5b0840fc8ca2", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.151351, "latency_ms": 7.835}
```


## 4. Drift check — `mlops/drift.py` (Part E, unit 5)

```
set PYTHONPATH=.
python mlops/drift.py
```

Output:

```
=== drift check setup ===
reference: C:\Users\aryou\OneDrive\Desktop\CAP STONE PROJECT\data\train.csv (9568 rows)
actual_a:  C:\Users\aryou\OneDrive\Desktop\CAP STONE PROJECT\data\test.csv (2392 rows)
actual_b:  shifted test (2392 rows) [distance_km+4, heavy_rain=598 = 25.0000%]
psi_bins=10 (reference quantiles, duplicate edges dropped), empty-bin epsilon=0.0001
not_model_feature flags: ['prep_time_min', 'rider_load']

=== results ===
      comparison         feature feature_type  not_model_feature  ks_statistic  ks_pvalue      psi  psi_bins    psi_flag
   test_vs_train           items      numeric              False      0.008048   0.999620 0.000744         6        none
   test_vs_train order_value_inr      numeric              False      0.013273   0.886114 0.001676        10        none
   test_vs_train     distance_km      numeric              False      0.014177   0.847073 0.003085        10        none
   test_vs_train   prep_time_min      numeric               True      0.014361   0.832381 0.002971        10        none
   test_vs_train      rider_load      numeric               True      0.004769   1.000000 0.000899         5        none
   test_vs_train      promo_used      numeric              False      0.008048   0.999620 0.000000         1        none
   test_vs_train         weather  categorical              False           NaN        NaN 0.000682         4        none
shifted_vs_train           items      numeric              False      0.008048   0.999620 0.000744         6        none
shifted_vs_train order_value_inr      numeric              False      0.013273   0.886114 0.001676        10        none
shifted_vs_train     distance_km      numeric              False      0.617845   0.000000 4.889613        10 significant
shifted_vs_train   prep_time_min      numeric               True      0.014361   0.832381 0.002971        10        none
shifted_vs_train      rider_load      numeric               True      0.004769   1.000000 0.000899         5        none
shifted_vs_train      promo_used      numeric              False      0.008048   0.999620 0.000000         1        none
shifted_vs_train         weather  categorical              False           NaN        NaN 0.232559         4 significant

=== flagged (psi >= 0.1) ===
      comparison     feature      psi  psi_bins    psi_flag  not_model_feature
shifted_vs_train distance_km 4.889613        10 significant              False
shifted_vs_train     weather 0.232559         4 significant              False

=== promo_used sanity ===
test_vs_train: bins=1 psi=0.000000 flag=none
shifted_vs_train: bins=1 psi=0.000000 flag=none

wrote C:\Users\aryou\OneDrive\Desktop\CAP STONE PROJECT\experiments\partE_drift.csv (2570 bytes)
```

Notes: KS + PSI (10 reference-quantile bins, duplicate edges dropped, 1e-4 epsilon added to
empty bins before renormalising). `promo_used` collapses to 1 bin (binary feature) so PSI is
0. `prep_time_min` and `rider_load` are monitored but flagged as `not_model_feature=True` in
the CSV (they are inputs, but the drift watch keeps them visible). Weather PSI is over
`clear/rain/heavy_rain/missing` (categorical). The shifted scenario makes `distance_km`
significant (PSI 4.889613, KS 0.617845) and `weather` significant (PSI 0.232559) as expected;
the real test split shows no drift (all PSI < 0.1).


## 5. Fairness audit — `mlops/fairness.py` (Part E, unit 6)

```
set PYTHONPATH=.
python mlops/fairness.py
```

Output:

```
=== fairness audit (cancel-risk, test split) ===
model: C:\Users\aryou\OneDrive\Desktop\CAP STONE PROJECT\models\cancel_pipeline.joblib
threshold: 0.59
test_rows: 2392  positives: 157  negatives: 2235
     city   n  actual_positives  predicted_positive  tp  fp  fn  tn  selection_rate  tpr_recall      fpr  precision
Bengaluru 518                33                  93  18  75  15 410        0.179537    0.545455 0.154639   0.193548
    Delhi 450                25                  70  14  56  11 369        0.155556    0.560000 0.131765   0.200000
Hyderabad 426                29                  72  18  54  11 343        0.169014    0.620690 0.136020   0.250000
   Mumbai 525                29                 110  18  92  11 404        0.209524    0.620690 0.185484   0.163636
     Pune 473                41                  83  21  62  20 370        0.175476    0.512195 0.143519   0.253012

demographic_parity_difference (max-min selection rate): 0.053968
equal_opportunity_difference (max-min TPR): 0.108495
selection_ratio (min/max selection rate): 0.742424
selection_ratio_below_0_80: True

interpretation_note: Small per-city positive counts make TPR/FPR unstable;
a difference here is a signal to monitor, not proof of unfair treatment.
mitigation_example: calibrate per-city thresholds or retrain with a fairness
constraint; trade-off: equalising one rate can worsen another (e.g. FPR) or
reduce overall cost performance at the chosen business threshold.

wrote C:\Users\aryou\OneDrive\Desktop\CAP STONE PROJECT\experiments\partE_fairness.csv (1098 bytes)
```

## 6. Docker packaging (Part E, unit 2 packaging evidence)

Docker is **not installed** on this machine (the brief's accepted fallback). The image is
therefore graded by reading `Dockerfile` and `.dockerignore`; the API was run locally with
Uvicorn/TestClient instead.

```
docker --version
```

```
docker : The term 'docker' is not recognized as the name of a cmdlet, function, script file, or operable program.
```

Commands that would be used when Docker is available:

```
docker build -t zomato-intel-api .
docker run --rm -p 8000:8000 zomato-intel-api
curl http://localhost:8000/health
```

Caveat (also in Dockerfile): `chroma_store/` is gitignored and not copied into the image.
`/health`, `/info`, `/predict/eta`, and `/predict/cancel-risk` work without it; `/support/ask`
returns the exact refusal string with `refused=true` and a `retrieval_error` marker when the
Chroma store is missing. To enable RAG answers in-container, build the store first
(`python scripts/partD_build_index.py`) and add `COPY chroma_store/ ./chroma_store/`.

## 7. Human-oversight bands - `mlops/oversight_bands.py` (Part E, unit 6)

Verbatim output of `python mlops/oversight_bands.py` (10 Dec 2026):

```
=== human-oversight bands (cancel-risk, test split) ===
model: models/cancel_pipeline.joblib
no-action edge: 0.59  <- models/cancel_threshold.json
call edge: 0.80  OOF precision 0.211285 -> 0.377301
fn_cost_inr: 120  fp_cost_inr: 15  call_cost_inr (assumption): 60
test_rows: 2392  positives: 157  flagged_at_threshold: 428
                band probability_range                         action          counterfactual_action  counterfactual_unit_cost_inr  orders  orders_per_1000  actual_cancellations  observed_cancel_rate  cost_if_no_action_per_1000_inr  cost_if_action_per_1000_inr cheaper_option  break_even_unit_cost_inr
           no_action      [0.00, 0.59)                      no action proactive confirmation message                         15.00    1964           821.07                    68                  0.03                        3,411.37                    12,316.05      no action                      4.15
confirmation_message      [0.59, 0.80) proactive confirmation message proactive confirmation message                         15.00     320           133.78                    45                  0.14                        2,257.53                     2,006.69         action                     16.88
  human_support_call      [0.80, 1.01)             human support call             human support call                         60.00     108            45.15                    44                  0.41                        2,207.36                     2,709.03      no action                     48.89

checks:
  band totals equal flagged_at_threshold: 428 == 428
  band totals equal test rows: 2392 == 2392

decision reading:
  no_action              no action cheaper by 8,904.68 INR per 1,000 (break-even unit cost 4.15 INR)
  confirmation_message   action cheaper   by 250.84 INR per 1,000 (break-even unit cost 16.88 INR)
  human_support_call     no action cheaper by 501.67 INR per 1,000 (break-even unit cost 48.89 INR)

top-band economics (reported, not hidden):
  observed cancel rate: 0.407407
  max call cost that breaks even: 48.89 INR
  fn value needed at 60 INR per call: 147.27 INR
  extra spend at 60 INR per call: 501.67 INR per 1,000 orders
```

Artefact: `experiments/partE_oversight_bands.csv` (982 bytes). The 428 band total is the same flag count the output gate in section 2 reports, asserted in code.

## 8. Fresh-clone reproduction - 10 Dec 2026

A clean clone of the pushed commit was reproduced end to end on a fresh virtual environment.

```
git clone https://github.com/shashank-43/capstone-project-by-shashank.git clone_10dec
cd clone_10dec
git rev-parse HEAD           -> 9726313 (same as origin/main)
python -m venv .venv && .venv\Scripts\python -m pip install -r requirements.txt   -> exit 0
$env:PYTHONPATH='.'; .venv\Scripts\python.exe <script>       (21 steps, README order)
```

The clone contains 105 tracked files and none of the gitignored runtime artefacts
(`chroma_store/`, `logs/predictions.jsonl`, venv, PDF, local notes). Dependencies installed from
`requirements.txt` alone: numpy 2.5.5, pandas 3.1.2, torch 2.15.0+cpu, transformers 5.24.1,
chromadb 1.5.9, fastapi 0.165.0.

### Step results — 21 of 21 exit 0, 21 min 05 s wall clock

| step | exit | seconds |
|---|---|---|
| `data/generate_data.py` | 0 | 0.9 |
| `scripts/partA_clean_and_audit.py` | 0 | 2.2 |
| `scripts/partB_eta_stage1.py` | 0 | 9.6 |
| `scripts/partB_eta_stage2.py` | 0 | 164.1 |
| `scripts/partB_cancel_stage1.py` | 0 | 12.9 |
| `scripts/partB_cancel_stage2.py` | 0 | 29.3 |
| `scripts/partB_cancel_stage3.py` | 0 | 9.8 |
| `scripts/partC_segmentation.py` | 0 | 2.7 |
| `scripts/partC_anomaly_recsys.py` | 0 | 3.0 |
| `scripts/partD_triage.py` | 0 | 557.8 |
| `scripts/partD_build_index.py` | 0 | 11.4 |
| `scripts/partD_retrieval_eval.py` | 0 | 13.1 |
| `scripts/partD_rag.py` | 0 | 73.8 |
| `scripts/partD_guardrails.py` | 0 | 24.1 |
| `scripts/partD_judge.py` | 0 | 302.3 |
| `tests/api_checks.py` | 0 | 20.9 |
| `mlops/pipeline_gates.py` | 0 | 2.6 |
| `mlops/monitoring.py` | 0 | 15.5 |
| `mlops/drift.py` | 0 | 2.3 |
| `mlops/fairness.py` | 0 | 3.0 |
| `mlops/oversight_bands.py` | 0 | 3.2 |

Key lines printed in the clone (same values as the reports):

- `CLEANED ROW COUNT: 11960`; `train rows: 9568  test rows: 2392  (test_size=0.2, seed=42)`.
- `baseline TEST RMSE (reporting only): 14.749624 min`; `single test evaluation: RMSE 4.910342 min | MAE 3.537458 | R^2 0.889160`; `chosen-model test RMSE is 66.71% lower than baseline`.
- `logistic + refund_issued + delivery_time_min: test ROC-AUC 0.997900` (leakage demonstration, reporting only).
- `mlops/pipeline_gates.py`: `RELEASE APPROVED: all 3 gates passed.`
- `tests/api_checks.py`: 59 of 59 assertions pass.
- `mlops/drift.py`: unshifted comparison all `none`; shifted comparison `significant` for `distance_km` (PSI 4.889613) and `weather` (PSI 0.232559).
- `mlops/fairness.py`: `selection_ratio 0.742424`, `selection_ratio_below_0_80: True`.
- `mlops/oversight_bands.py`: `band totals equal flagged_at_threshold: 428 == 428`.

### Determinism of the regenerated artefacts

Every script was rerun from scratch, so the clone rebuilt the data, the two joblib pipelines, the
neural checkpoint, the Chroma index and every experiment CSV. The rebuilt artefacts were then
compared with the committed bytes:

| artefact | regenerated | committed / recorded | match |
|---|---|---|---|
| `data/train.csv` SHA-256 | `6562cc15e32b…67a411` | `data_version` in `experiments/experiment_log.csv` | yes |
| `models/eta_pipeline.joblib` SHA-256 | `29eb982a7a4e…dd1403ed4` | `29eb982a…` in `reports/partB_eta_model.md` | yes |
| `models/cancel_pipeline.joblib` SHA-256 | `5b0840fc8ca2…839c4915` | `5b0840fc…` in `reports/partB_cancel_risk.md` | yes |
| `models/cancel_threshold.json` | unchanged | `git diff --quiet HEAD --` returns 0 | yes |
| `experiments/experiment_log.csv` | unchanged | git status clean | yes |
| `experiments/partD_judge_scores.csv`, `partD_overlap_scores.csv` | unchanged | git status clean | yes |

`git status --porcelain` in the clone after the full run reports **two files**, and the only
differing column in either is the wall-clock timer:

```
 M experiments/partD_golden_answers.csv
 M experiments/partD_oos_decisions.csv
```

| file | rows | columns that differ |
|---|---|---|
| `experiments/partD_golden_answers.csv` | 16 | `elapsed_s` only |
| `experiments/partD_oos_decisions.csv` | 8 | `elapsed_s` only |

Answer text, `refused`, `sources`, `top_similarity`, `top_doc_id`, `threshold`, `expected_rank`,
`hit_at_3` and every judge score were identical, which means the greedy Qwen 0.5B generation is
reproducible here and only its measured latency is not. This is stated rather than cleaned away:
a grader who reruns the chain will see those two files dirty, and that is expected.

### What this run does and does not prove

It proves the committed code, pinned dependencies, fixed seeds and saved artefacts reproduce the
reported numbers from a clean checkout with no local state. It does not prove the Docker image
builds, because Docker is not installed (section 6), and it does not test a different OS or GPU,
which the project does not use.

