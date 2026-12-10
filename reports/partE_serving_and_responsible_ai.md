# Part E — Serving, MLOps and responsible AI

**Status (10 Dec 2026):** sections 1–7 complete and verified. Every number below is printed by the committed code and reproduced in `docs/verification_log.md`.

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

## 2. Packaging and configuration

- `requirements.txt` pins direct dependencies (CPU-only torch via extra index URL inside the file). Install with `python -m pip install -r requirements.txt`.
- `Dockerfile` uses `python:3.12-slim`, sets `PYTHONPATH=/app`, installs `libgomp1` (needed by XGBoost on Debian slim), copies `requirements.txt` then installs deps before copying code (layer caching), copies only runtime artefacts (`app/`, `src/`, `guardrails/`, `mlops/`, `models/`, `prompts/`, small JSON data files), exposes 8000 and runs `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- `.dockerignore` excludes `.git`, venvs, caches, `chroma_store/`, `logs/`, CSV data, experiments/reports/docs/tests/scripts.
- **Docker not installed** on the dev machine (`docker --version` not recognized). This is the brief's accepted fallback: the Dockerfile is graded by reading; the API was run locally (Uvicorn/TestClient). Evidence in `docs/verification_log.md` section 6.
- Container caveat: `chroma_store/` is gitignored and not copied. `/health`, `/info`, `/predict/eta`, `/predict/cancel-risk` work; `/support/ask` returns the exact refusal string with `refused=true` and `retrieval_error` when the store is missing. Build the store (`python scripts/partD_build_index.py`) and add `COPY chroma_store/ ./chroma_store/` to enable RAG answers.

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

Results (`experiments/partE_drift.csv`). Bin count is the number of PSI bins that survive duplicate-edge removal; KS is undefined for the categorical `weather` row.

**Table 5a — `data/test.csv` vs `data/train.csv` (no shift injected)**

| feature | model feature | PSI bins | KS | KS p | PSI | flag |
|---|---|---|---|---|---|---|
| `items` | yes | 6 | 0.008048 | 0.999620 | 0.000744 | none |
| `order_value_inr` | yes | 10 | 0.013273 | 0.886114 | 0.001676 | none |
| `distance_km` | yes | 10 | 0.014177 | 0.847073 | 0.003085 | none |
| `prep_time_min` | no (monitored input) | 10 | 0.014361 | 0.832381 | 0.002971 | none |
| `rider_load` | no (monitored input) | 5 | 0.004769 | 1.000000 | 0.000899 | none |
| `promo_used` | yes | 1 | 0.008048 | 0.999620 | 0.000000 | none |
| `weather` (categorical) | yes | 4 | n/a | n/a | 0.000682 | none |

**Table 5b — shifted test copy vs `data/train.csv` (`distance_km + 4`; other-weather rows relabelled `heavy_rain` until exactly 598/2,392 = 25%)**

| feature | model feature | PSI bins | KS | KS p | PSI | flag |
|---|---|---|---|---|---|---|
| `items` | yes | 6 | 0.008048 | 0.999620 | 0.000744 | none |
| `order_value_inr` | yes | 10 | 0.013273 | 0.886114 | 0.001676 | none |
| `distance_km` | yes | 10 | 0.617845 | < 1e-300 | **4.889613** | **significant** |
| `prep_time_min` | no (monitored input) | 10 | 0.014361 | 0.832381 | 0.002971 | none |
| `rider_load` | no (monitored input) | 5 | 0.004769 | 1.000000 | 0.000899 | none |
| `promo_used` | yes | 1 | 0.008048 | 0.999620 | 0.000000 | none |
| `weather` (categorical) | yes | 4 | n/a | n/a | **0.232559** | **significant** |

`promo_used` collapses to one bin because it is binary, so its PSI is 0 by construction rather than by evidence; the metric cannot detect drift on it and the raw positive rate is checked instead. `prep_time_min` and `rider_load` are monitored even though they are excluded from the model, because a change there is the earliest signal that the order mix has moved.

The check correctly flags the injected shift and stays quiet on the real test split: the largest unshifted PSI is 0.003085, two orders of magnitude below the 0.2 retraining line. **Retraining rule:** a feature above 0.2 on two consecutive weekly comparisons triggers investigation, and retraining only if the monitored precision/recall on labelled outcomes has also fallen; a single flag without performance loss means monitoring, not retraining.

## 6. Fairness, privacy, model cards, human oversight

### Fairness (cancel-risk, test, threshold 0.59)

**Table 6a — per-city decisions at threshold 0.59** (`mlops/fairness.py`, `experiments/partE_fairness.csv`)

| city | orders | actual cancellations | selection rate | TPR (equal opportunity) | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1795 | 0.5455 | 0.1546 | 0.1935 |
| Delhi | 450 | 25 | 0.1556 | 0.5600 | 0.1318 | 0.2000 |
| Hyderabad | 426 | 29 | 0.1690 | 0.6207 | 0.1360 | 0.2500 |
| Mumbai | 525 | 29 | 0.2095 | 0.6207 | 0.1855 | 0.1636 |
| Pune | 473 | 41 | 0.1755 | 0.5122 | 0.1435 | 0.2530 |

Aggregate measures: demographic parity difference **0.053968** (max − min selection rate), equal-opportunity difference **0.108495** (max − min TPR), selection ratio **0.742424** (< 0.80, flagged).

**Interpretation (honest):** positives per city are small (25–41 of 157 total), so TPR and FPR are noisy. The <0.80 selection ratio (Mumbai vs Delhi) is a monitoring signal, not proof of unfair treatment. **Mitigation:** calibrate per-city thresholds or retrain with a fairness constraint; **trade-off:** equalising one rate can worsen another (e.g. FPR) or reduce overall cost performance at the business threshold.

### Privacy and data handling

Every column of the six generated CSVs and every key of the two generated JSON files is classified below. "Identifiers" means it can name or single out a person; "quasi-identifiers" can narrow a person down when joined with other fields; "non-identifying" describes an order, a business entity or an aggregate.

**Table 6b — column classification**

| file | field | class | why |
|---|---|---|---|
| `orders.csv` | `order_id` | direct identifier | unique record key; links to other files |
| `orders.csv` | `customer_id` | direct identifier | joins to a person-level row in `customers.csv` |
| `orders.csv` | `restaurant_id` | non-identifying | business entity, not a person |
| `orders.csv` | `order_ts` | quasi-identifier | a timestamp plus city can single out a rare order |
| `orders.csv` | `city` | quasi-identifier | coarse geography, narrows the population |
| `orders.csv` | `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather`, `payment_mode`, `promo_used` | non-identifying | order attributes |
| `orders.csv` | `delivery_time_min`, `cancelled`, `refund_issued` | non-identifying | outcome labels |
| `restaurants.csv` | `restaurant_id` | non-identifying | business entity |
| `restaurants.csv` | `cuisine`, `rating`, `avg_prep_min`, `price_tier` | non-identifying | business attributes |
| `customers.csv` | `customer_id` | direct identifier | person-level key |
| `customers.csv` | `city` | quasi-identifier | as above |
| `customers.csv` | `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` | non-identifying | behavioural aggregates, no name or contact field |
| `interactions.csv` | `user_id` | direct identifier | rating-panel key (not the `customer_id` space) |
| `interactions.csv` | `restaurant_id` | non-identifying | business entity |
| `interactions.csv` | `rating` | non-identifying | 1–5 score |
| `tickets.csv` | `ticket_id` | direct identifier | unique record key |
| `tickets.csv` | `text` | quasi-identifier | free text can contain names or phone numbers if a real customer writes it |
| `tickets.csv` | `category` | non-identifying | one of six labels |
| `anomaly_truth.csv` | `order_id` | direct identifier | linkable record key |
| `help_center.json` | `doc_id` | non-identifying | policy code |
| `help_center.json` | `text` | non-identifying | public policy text |
| `golden_set.json` | `question` | non-identifying | hand-written evaluation question |
| `golden_set.json` | `expected_doc_id` | non-identifying | policy code |

The three JSON fixtures added for Part D (`oos_questions.json`, `guardrail_tests.json`, `golden_key_facts.json`) contain questions, test strings and policy key facts only: no personal data. Web addresses inside the guardrail fixtures are test inputs.

**Definitions.** *Pseudonymisation* replaces direct identifiers with artificial tokens that someone holding the mapping can reverse, so the data stays personal data. *Anonymisation* removes the link irreversibly, so no record can be attributed to a person even with additional data.

**Decision on prediction logs:** logs store **no identifiers at all**, not even pseudonymised ones. A line contains `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence` and `latency_ms`; the request body, `customer_id`, `order_id` and `ticket_id` are never written. There is therefore no mapping table to leak or reverse, and a log line cannot be joined back to an order.

The rest of the data-handling position:
- No real PII: the dataset is synthetic (`data/generate_data.py`, seed 2026), so no real person is described.
- The API request schema is minimal (11 order-time fields) and `extra="forbid"` rejects post-outcome/leaky fields before they reach the model.
- The output guard masks e-mails, ten-digit mobiles and sixteen-digit card-like numbers, and removes non-allow-listed links before a support answer leaves the service.
- Model files are joblib/pickle: load only trusted local artefacts, never untrusted uploads, because unpickling executes code.

### Model cards
- `docs/model_card_eta.md` — intended use, data, overall+city+distance-band metrics (incl. distance-missing segment), limitations, ethics.
- `docs/model_card_cancel_risk.md` — same plus threshold 0.59, test cost 5,537.21 INR/1,000, and per-city fairness caveat.

### Human oversight

The score is decision support, not an automatic cancellation or penalty. Three bands, priced on the test split by `mlops/oversight_bands.py` (`experiments/partE_oversight_bands.csv`). "Cost if no action" is every actual cancellation in the band at 120 INR; "cost if action" is contacting every order in the band at the action's unit cost.

**Table 6c — oversight bands and their cost at threshold 0.59**

| band | orders per 1,000 | actual cancellations | observed rate | action | cost if no action (INR) | cost if action (INR) | cheaper |
|---|---|---|---|---|---|---|---|
| p < 0.59 | 821.07 | 68 | 0.0346 | no action (a 15 INR contact here would cost 12,316.05) | 3,411.37 | 12,316.05 | no action |
| 0.59 ≤ p < 0.80 | 133.78 | 45 | 0.1406 | proactive confirmation message, 15 INR | 2,257.53 | 2,006.69 | action |
| p ≥ 0.80 | 45.15 | 44 | 0.4074 | human support call, 60 INR | 2,207.36 | 2,709.03 | no action at 60 INR |

Band totals are asserted to reproduce the 428 flagged orders reported by the output gate, so the policy and the gate cannot drift apart. Edges: 0.59 is the Stage 2b cost-optimal threshold; 0.80 is where OOF precision roughly doubles (0.211285 → 0.377301), read from the committed sweep rather than asserted.

**Honest reading of the top band.** At the brief's 120 INR value for a missed cancellation, a 60 INR call is not cost-justified: the band's break-even call cost is **48.89 INR**, and a prevented cancellation would have to be worth **147.27 INR** for the call to pay for itself. The extra spend is **501.67 INR per 1,000 orders**. The band is kept as the policy for the highest-risk orders because an operations manager calling the 44 orders most likely to be cancelled buys service recovery and complaint avoidance that this table does not price; if that value is judged below 147 INR, the correct action is to cap the call at 48 INR or drop the band, not to leave the table implying a benefit it does not show.

Support assistant oversight: answers below dense-cosine 0.30 are refused with no generation; injection, threat/harassment/hate and self-harm are handled before retrieval; known limits (three near-OOS leaks, a weak 0.5B level-2 guard) are documented so a human reviews flagged and low-confidence cases.

## 7. Version control and reproduction

- Repo is git-tracked; work landed as small, pushed commits on distinct days (1-10 Dec) with 5+ word messages. Release/deploy state is the pushed `main` commit (verified with `git status -sb` no-ahead and HEAD == origin/main after each push).
- Artefacts are versioned by content hash in API responses (`eta_pipeline@29eb982a7a4e`, `cancel_pipeline@5b0840fc8ca2`) and thresholds/metadata are stored in `models/*.json`.
- Reproduction (from repo root, venv active, `PYTHONPATH=.`): run the verify commands in `SESSION_STATE.md` / README in order (data -> Part B/C/D scripts -> `tests/api_checks.py` -> `mlops/pipeline_gates.py` -> `mlops/monitoring.py` -> `mlops/drift.py` -> `mlops/fairness.py` -> `mlops/oversight_bands.py`). All numbers in this report are produced by those commands (see `docs/verification_log.md`). On 10 Dec 2026 the whole chain was rerun from a fresh clone and a fresh virtual environment: 21 of 21 steps exited 0 in 21 min 05 s, the regenerated `data/train.csv` and both joblib pipelines matched their recorded SHA-256 values byte for byte, and the only files left dirty were two Part D CSVs differing solely in their `elapsed_s` timing column (verification log section 8).
- Runtime notes: local CPU-only (Qwen 0.5B cached under user HF cache); `chroma_store/` and `logs/` are gitignored runtime artefacts; Docker unavailable locally (fallback documented).
