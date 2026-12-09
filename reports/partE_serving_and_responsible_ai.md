# Part E — Serving, MLOps and responsible AI

**Status (9 Dec 2026):** sections 1-7 complete and verified. Every number below is printed by the committed code and reproduced in `docs/verification_log.md`.

The service runs the exact artefacts produced by Parts B and D: the two joblib pipelines in
`models/`, the persisted decision thresholds in `models/cancel_threshold.json` and
`models/rag_threshold.json`, the Part D retrieval modules in `app/`, and the Part D
guardrails in `guardrails/`. Nothing is refitted at serving time and no threshold is
hard-coded in the API.

---

## 1. Serving API

### Endpoints

`app/main.py` exposes six routes:

| route | method | request | response |
|---|---|---|---|
| `/` | GET | none | welcome message and the list of endpoints |
| `/health` | GET | none | `{"status": "ok"}` |
| `/info` | GET | none | model names, versions, persisted thresholds, numeric/categorical feature lists, accepted request fields |
| `/predict/eta` | POST | `OrderFeatures` | `eta_minutes`, `model_version` |
| `/predict/cancel-risk` | POST | `OrderFeatures` | `cancel_probability`, `flag`, `threshold`, `model_version` |
| `/support/ask` | POST | `{"question": str}` | `answer`, `refused`, `sources`, `threshold`, `top_similarity`, `guardrails` |

### Request contract

The two numeric endpoints accept exactly the eleven columns known when an order is placed:
`restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`,
`prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used`. The Pydantic model
sets `extra="forbid"`, so a client that sends `cancelled`, `refund_issued` or
`delivery_time_min` receives **422** instead of a silently better prediction. That is the
leakage register of Part B enforced at the network boundary, not just in the training code.

Field constraints follow Part A: `items >= 1` (zero-item orders were removed as impossible),
`distance_km > 0`, `prep_time_min >= 0`, `rider_load >= 0`, `promo_used ∈ {0, 1}`,
`city` one of the five standardised cities, `payment_mode` one of four, and `weather` one of
`clear` / `rain` / `heavy_rain`. A missing `weather` is therefore a 422, which is
deliberate: the offline evaluation imputes missing weather on the test set, but an API
cannot guess whether a client withheld a value or the value was genuinely absent, so it
rejects the body and lets the caller decide. `order_ts` is validated as a real timestamp
with the two formats that occur in the data (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`);
a string that `build_features` would silently coerce to `NaT` is rejected instead.

### Same code path as training

Both saved pipelines start with
`FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. The API builds
one row from the request and calls `pipeline.predict` / `pipeline.predict_proba`; it never
re-implements feature engineering. The training-set restaurant frequency counts are inside
the pickled pipeline, so they cannot be recomputed from request traffic. The
training-serving skew check in `tests/api_checks.py` compares the HTTP answer with a fresh
load of the same joblib artefact on the same CSV row and requires agreement within `1e-9`.

### Model versions

At startup the service loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`,
`models/cancel_threshold.json` and `models/rag_threshold.json` exactly once and hashes the
two model files. The version string is the file name plus the first twelve hex characters
of its SHA-256:

- ETA: `eta_pipeline@29eb982a7a4e` (the same `29eb982a…` hash recorded in
  `reports/partB_eta_model.md`);
- cancellation: `cancel_pipeline@5b0840fc8ca2` (the same `5b0840fc…` hash recorded in
  `reports/partB_cancel_risk.md`).

A response therefore cannot claim a version that is not the version of the bytes on disk.
The cancellation flag is `1` exactly when `cancel_probability >= chosen_threshold` (0.59),
and the threshold is returned with every response so a caller never has to guess it.

### Support assistant path

`/support/ask` applies the Part D chain in order:

1. **Input guard** (`guardrails.input_guard.screen_input`): keyword level 1 OR local-model
   level 2 blocks an injection attempt; harmful content is classified into the self-harm
   (supportive), threat/harassment/hate (blocked) or angry-but-civil (allowed) policy. A
   blocked request never reaches retrieval or generation, and self-harm receives the
   supportive message, so `refused` is `false` for it: a crisis message is answered, not
   refused.
2. **Retrieval and threshold** (`app.assistant.answer`): cross-encoder ranking over the
   hybrid top 10, with the out-of-scope decision taken from dense cosine similarity
   (`1 - distance` in the cosine Chroma collection) against the persisted 0.30 threshold.
   Below the threshold the exact refusal string is returned and no tokens are generated.
3. **Output guard** (`guardrails.output_guard.scrub_output`): e-mails, ten-digit mobile
   numbers and sixteen-digit card-like numbers are masked, and links outside the allow-list
   are removed before the answer leaves the service.

Retrieval failures (for example a container without the gitignored `chroma_store/`) are
caught and returned as the exact refusal string with `refused: true` and a
`retrieval_error` marker in the `guardrails` object. That matches the brief's container
caveat and keeps the failure visible instead of crashing the route.

The local Qwen weights are loaded lazily on the first support request and cached for the
process, so `/predict/eta` and `/predict/cancel-risk` start without a one-gigabyte model
load; the two joblib artefacts and both thresholds are still loaded once at startup. On
CPU the guard and generation stages dominate support latency.

### Evidence

`tests/api_checks.py` runs 59 assertions and exits 0 (full output in
`docs/verification_log.md`): all endpoints 200 on valid input, API-vs-offline equality on
five test rows within `1e-9`, `items = 0` → 422, leaked `cancelled` field → 422, injection
refused with no sources, far-domain question refused by the similarity threshold with no
sources. The five rows are drawn from the 2,114 test rows that have no missing value in any
model-used column.

---

## 3. Release gates

`mlops/pipeline_gates.py` runs three gates against the artefacts that are actually served
and exits non-zero if any fails. It loads the saved pipelines instead of refitting, so a
stale or corrupted model fails the release rather than being silently replaced. The test
split is used for reporting only; no gate retunes anything.

### Gate 1 — data quality (`data/train.csv`)

| check | rule | result |
|---|---|---|
| imputation completeness | design matrix has no NaN after the pipeline's imputer | pass |
| expected feature count | exactly 33 columns, matching the promoted pipeline | pass, `(9568, 33)` |
| binary target | `cancelled` contains only 0/1 | pass |
| no constant input | every raw model input has more than one value | pass |
| minority share | at least 5% | pass, `0.065426` |

The 33 columns are the frozen design of the served ETA pipeline; the gate compares the
transformed width with `EXPECTED_FEATURE_COUNT` and with the fitted
`get_feature_names_out()` length, so a new data schema or a mis-promoted pipeline fails
loudly until the constant is deliberately updated. Constant-feature detection runs on the
raw inputs (`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`,
`promo_used`, `city`, `weather`, `payment_mode`), not on derived columns.

The 5% floor is a configurable release policy, not a statistical law. Cancellations are
6.54% of orders here, above the floor; a genuinely rare event (a voluntary product
cancellation at 0.1%) would fail the default, so `--min-minority-share` allows a lower
value only with a written risk acceptance.

### Gate 2 — model quality

| check | rule | result |
|---|---|---|
| ETA improvement | test RMSE at least 30% below the train-mean baseline | pass, `4.910342` vs `14.749624` = **66.71%** lower |
| cancellation signal | test PR-AUC at least 2× the training positive rate | pass, `0.326859` vs `2 × 0.065426 = 0.130853` (4.996×) |
| probability sanity | no NaN, no value outside `[0, 1]` | pass |

The baseline mean is recomputed from the training file rather than hard-coded, so the gate
still means something if the data is regenerated.

### Gate 3 — output contract

| check | rule | result |
|---|---|---|
| labels | cancel-risk flags only 0 and 1 | pass |
| ETA sign | every ETA prediction is positive and finite | pass |
| probability range | every probability is finite | pass |

On the test split the gate produces **428 flags out of 2,392 rows** at threshold 0.59,
matching the confusion matrix in `reports/partB_cancel_risk.md` (TP 89 + FP 339 = 428).

### Failure demonstration

A copy of `data/train.csv` with `promo_used` forced to 0 makes gate 1 fail with
`constant model input(s): ['promo_used']`; the script prints `RELEASE BLOCKED: 1 of 3 gates
failed` and exits 1. The model and output gates still pass because the fitted pipelines and
the test split are unchanged, which is the correct attribution: the defect is in the
training data, not in the model. Both runs are pasted verbatim in
`docs/verification_log.md`.


---

## 2. Packaging and configuration

- `requirements.txt` pins direct dependencies (CPU-only torch via extra index URL inside the file). Install with `python -m pip install -r requirements.txt`.
- `Dockerfile` uses `python:3.12-slim`, sets `PYTHONPATH=/app`, installs `libgomp1` (needed by XGBoost on Debian slim), copies `requirements.txt` then installs deps before copying code (layer caching), copies only runtime artefacts (`app/`, `src/`, `guardrails/`, `mlops/`, `models/`, `prompts/`, small JSON data files), exposes 8000 and runs `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- `.dockerignore` excludes `.git`, venvs, caches, `chroma_store/`, `logs/`, CSV data, experiments/reports/docs/tests/scripts.
- **Docker not installed** on the dev machine (`docker --version` not recognized). This is the brief's accepted fallback: the Dockerfile is graded by reading; the API was run locally (Uvicorn/TestClient). Evidence in `docs/verification_log.md` section 6.
- Container caveat: `chroma_store/` is gitignored and not copied. `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk` work; `/support/ask` returns the exact refusal string with `refused=true` and `retrieval_error` when the store is missing. Build the store (`python scripts/partD_build_index.py`) and add `COPY chroma_store/ ./chroma_store/` to enable RAG answers.

## 4. Logging and monitoring

### Structured prediction logs
`app/main.py` writes one JSON line per prediction request to `logs/predictions.jsonl` (gitignored) with fields: `timestamp` (UTC ISO), `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`. It never logs raw request bodies, PII, or secrets. (See verification log section 3 for 20 sample lines.)

### Metrics
`mlops/monitoring.py` sends 200 simulated `/predict/cancel-risk` requests via `TestClient` and reports:
- counter: `total_predictions=200`, `total_errors=0`
- gauge: share flagged in the last 100 = `18/100 = 0.180000` (window of 100)
- latency (ms): P50 `11.574`, P95 `12.388`, P99 `13.784`, min `10.916`, max `63.048` (n=200)

**Why P99 matters more than the average:** P99 shows the worst tail latency real users hit; an acceptable average can hide a small but painful share of slow requests that break user trust or SLOs.

## 5. Drift checks

`mlops/drift.py` compares reference `data/train.csv` (9,568) against (a) `data/test.csv` and (b) a shifted test copy (`distance_km + 4`, other-weather rows relabelled to `heavy_rain` until heavy_rain is exactly 598/2,392 = 25%, seed 42). Method: two-sample KS + PSI (10 reference-quantile bins, duplicate edges dropped, 1e-4 epsilon on empty bins then renormalised). Weather PSI is categorical over `clear/rain/heavy_rain/missing`. `prep_time_min` and `rider_load` are monitored but marked `not_model_feature=True` in the CSV (kept visible as inputs). Thresholds: <0.1 none, 0.1-0.2 monitor, >0.2 significant.

Results (`experiments/partE_drift.csv`):
- `test_vs_train`: all PSI < 0.003 (none). Largest KS 0.014361 (prep_time_min, p=0.832).
- `shifted_vs_train`: `distance_km` PSI **4.889613** (KS 0.617845, p~0) = significant; `weather` PSI **0.232559** = significant. All other features unchanged (none).
- `promo_used` collapses to 1 bin (binary) -> PSI 0.0 in both comparisons, as expected.

The check correctly flags the injected shift and stays quiet on the real test split.

## 6. Fairness, privacy, model cards, human oversight

### Fairness (cancel-risk, test, threshold 0.59)
Per-city metrics (`mlops/fairness.py`, `experiments/partE_fairness.csv`): selection rates 0.1556 (Delhi) to 0.2095 (Mumbai); TPR 0.5122 (Pune) to 0.6207 (Hyderabad/Mumbai); FPR 0.1318-0.1855; precision 0.1636-0.2530. Aggregate: demographic parity difference 0.053968, equal-opportunity difference 0.108495, selection ratio 0.742424 (< 0.80, flagged).

**Interpretation (honest):** positives per city are small (25-41 of 157 total), so TPR/FPR are noisy. The <0.80 selection ratio (Mumbai vs Delhi) is a monitoring signal, not proof of unfair treatment. **Mitigation:** calibrate per-city thresholds or retrain with a fairness constraint; **trade-off:** equalising one rate can worsen another (e.g. FPR) or reduce overall cost performance at the business threshold.

### Privacy / data handling
- No real PII: dataset is synthetic (generator seed 2026). `customer_id`/`order_id` are identifiers and are excluded from model features.
- API request schema is minimal (11 order-time fields) and `extra="forbid"` rejects post-outcome/leaky fields. Prediction logs store only timestamp/model/endpoint/prediction/confidence/latency — never raw bodies, PII, or keys.
- Output guard masks e-mails/10-digit mobiles/16-digit card-like numbers and removes non-allow-listed links before support answers leave the service.
- Model files are joblib/pickle: load only trusted local artefacts (never untrusted uploads).

### Model cards
- `docs/model_card_eta.md` — intended use, data, overall+city+distance-band metrics (incl. distance-missing segment), limitations, ethics.
- `docs/model_card_cancel_risk.md` — same plus threshold 0.59, test cost 5,537.21 INR/1,000, and per-city fairness caveat.

### Human oversight
- Cancellation score is decision support for a cheap proactive action (confirmation call), not automatic cancellation/penalty. Threshold and cost are business-configurable (`cancel_threshold.json`).
- Support assistant refuses below dense-cosine 0.30 and returns exact refusal; blocked/ supportive cases handled by guardrails before retrieval/generation. Known limits (3 near-OOS leaks, weak 0.5B L2 guard) are documented, so a human can review flagged/low-confidence cases.

## 7. Version control and reproduction

- Repo is git-tracked; work landed as small, pushed commits on distinct days (1-9 Dec) with 5+ word messages. Release/deploy state is the pushed `main` commit (verified with `git status -sb` no-ahead and HEAD == origin/main after each push).
- Artefacts are versioned by content hash in API responses (`eta_pipeline@29eb982a7a4e`, `cancel_pipeline@5b0840fc8ca2`) and thresholds/metadata are stored in `models/*.json`.
- Reproduction (from repo root, venv active, `PYTHONPATH=.`): run the verify commands in `SESSION_STATE.md` / README in order (data -> Part B/C/D scripts -> `tests/api_checks.py` -> `mlops/pipeline_gates.py` -> `mlops/monitoring.py` -> `mlops/drift.py` -> `mlops/fairness.py`). All numbers in this report are produced by those commands (see `docs/verification_log.md`).
- Runtime notes: local CPU-only (Qwen 0.5B cached under user HF cache); `chroma_store/` and `logs/` are gitignored runtime artefacts; Docker unavailable locally (fallback documented).
