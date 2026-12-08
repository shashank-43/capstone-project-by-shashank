# Part E — Serving, MLOps and responsible AI

**Status (8 Dec 2026):** sections 1 and 3 complete and verified. Sections 2, 4, 5, 6 and 7
are added as their units are finished. Every number below is printed by the committed
code and reproduced in `docs/verification_log.md`.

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
