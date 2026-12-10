# Capstone Project by Shashank

**Zomato Order Intelligence Platform: Delivery-Time, Cancellation-Risk and Support-Assistant System.**

A single, reproducible, production-minded machine-learning system built on a synthetic
food-delivery dataset: cleaned and audited orders, a delivery-time (ETA) regressor, a
cancellation-risk classifier with business-cost thresholding, a PyTorch challenger, customer
segmentation, anomaly detection, an item-based restaurant recommender, a retrieval-augmented
support assistant with guardrails, and a monitored FastAPI service.

> The dataset is synthetic and is produced by `data/generate_data.py` (seed 2026). This is a
> fictional exercise; no real Zomato data, policy or system is involved.

## Submission

This repository is the single submission: one public repository, one branch (`main`), and one
link — `https://github.com/shashank-43/capstone-project-by-shashank/tree/main`. All Part A–E
code, generated data, reports, saved models, prompts and the verification log are on that
commit. There is no second repository, hosted app, notebook, dashboard, image or video in the
deliverable, and no API key or secret is required or committed.

The brief's deadline is 11:59 PM IST on 20 December 2026; the work was finished on 10 December
and the reproduction run in `docs/verification_log.md` was executed against the pushed commit.

---

## Repository layout

```
data/        generator, generated data, train/test splits
src/         importable modules (cleaning, features)
scripts/     runnable scripts, one or more per Part
reports/     Markdown reports for Parts A-E
experiments/ experiment log
models/      saved pipelines, threshold and neural checkpoint
prompts/     triage, RAG and judge prompts
app/         FastAPI application
guardrails/  input and output guardrails (top-level package, not inside app/)
mlops/       release gates, monitoring, drift
tests/       plain-Python API checks
docs/        verification log, model cards, decision records
logs/        prediction log (gitignored at run time)
```

## Environment

* Python 3.12 (developed on 3.12.10).
* Local virtual environment kept outside the repository so cloud sync does not touch it.
* Install dependencies:

```
python -m pip install -r requirements.txt
```

`requirements.txt` pins every direct dependency, including a CPU-only PyTorch build declared
with an extra wheel index inside `requirements.txt`, because no GPU is used.

All scripts are run **from the repository root** with the root on `PYTHONPATH`, so that
`import src`, `import app`, `import guardrails` and `import mlops` resolve:

```
set PYTHONPATH=.
python scripts/<script>.py
```

Every script fixes random seed **42**; the data generator keeps seed **2026**.

## Free-path choices

| Dependency | Choice | Note |
|---|---|---|
| Language model (triage, answers, judge) | local `Qwen2.5-0.5B-Instruct` on CPU | 16 GB RAM available, so no stub is needed; runs offline after the first download |
| Embedding model | `all-MiniLM-L6-v2`, 384-dimensional, normalised | free and local |
| Vector store | ChromaDB in-process with local persistence | `chroma_store/` is gitignored and rebuilt by a script |
| Cross-encoder re-ranker | free Hugging Face cross-encoder, run locally | `cross-encoder/ms-marco-MiniLM-L-6-v2`, used in Part D |
| Docker | **not installed**; `Dockerfile` and `.dockerignore` are committed and the API is run locally with Uvicorn | permitted fallback, stated in `docs/verification_log.md` |

---

## Data dictionary — `orders.csv`

The raw file is deliberately dirty; `src/cleaning.py::clean_orders` fixes it in four steps.

| Column | Meaning |
|---|---|
| `order_id` | order identifier (unique, 12,000 real orders) |
| `customer_id` | joins `customers.csv` |
| `restaurant_id` | joins `restaurants.csv` |
| `order_ts` | order time as **text in two formats**: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| `city` | inconsistent case, stray spaces, and the spelling "Bangalore" |
| `items` | number of items |
| `order_value_inr` | basket value in INR; some rows stored as text such as `INR 1,240` |
| `distance_km` | restaurant-to-customer distance |
| `prep_time_min` | kitchen preparation time |
| `rider_load` | orders already assigned to the rider |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text `NA` |
| `payment_mode` | `upi`, `card`, `cod`, `wallet` |
| `promo_used` | 0/1 |
| `delivery_time_min` | **target of Part B Stage 1 (ETA regression)** |
| `cancelled` | **target of Part B Stage 2 (cancellation risk)**, 0/1 |
| `refund_issued` | 0/1, recorded after the order outcome — leaky by construction |

`data/train.csv` and `data/test.csv` add one derived column:

| Column | Meaning |
|---|---|
| `is_value_outlier` | 1 when `order_value_inr` falls outside the IQR fences computed on the training split |

## Other generated files

| File | Contents |
|---|---|
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1–3); 240 restaurants |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; 1,800 customers drawn from three hidden behavioural segments (used in Part C) |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (1–5) — a separate rating panel of 3,000 users × 80 restaurants; `user_id` is **not** a `customers.csv` id |
| `tickets.csv` | `ticket_id`, `text`, `category` — 600 support tickets over six categories |
| `help_center.json` | 18 policy documents (`doc_id`, `text`) |
| `golden_set.json` | 16 questions with `expected_doc_id` |
| `anomaly_truth.csv` | `order_id` of the 120 injected abnormal baskets; used only to score detectors in Part C |

---

## Reproduction commands

Run in this order from the repository root. Each command prints the result noted beside it.

### Data generation

```
set PYTHONPATH=.
python data/generate_data.py
```

Prints `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400`,
`cancel rate (clean): 0.0653 | restaurants 240 | customers 1800`, and
`interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16`.

### Part A — data foundation and statistical audit

```
set PYTHONPATH=.
python scripts/partA_clean_and_audit.py
```

Prints the cleaning log (`12,400 → 12,000 → 12,000 → 12,000 → 11,960` rows,
`1,245 → 1,200 → 1,440 → 1,440 → 1,437` missing cells), the split sizes (9,568 / 2,392),
the NumPy-vs-pandas maximum absolute difference (`1.066e-13`), the skewness and correlation
tables and all four hypothesis tests. It writes `data/train.csv`, `data/test.csv`,
`data/train_imputed.csv` and `data/test_imputed.csv`. Full narrative:
`reports/partA_data_audit.md`.

### Part B Stage 1a — ETA features, leakage register, linear and KNN

```
set PYTHONPATH=.
python scripts/partB_eta_stage1.py
```

Prints the baseline (train mean 53.916607 min, test RMSE 14.749624 min, 30% target ≤ 10.324737 min), the leakage register, the full-rank check (`34 = 33 + 1`), the linear CV RMSE (4.784056 ± 0.141785), the odd-k 3–31 table (best k = 15) and the three largest linear coefficients. Full narrative: `reports/partB_eta_model.md`.

### Part B Stage 1b — regularisation, trees, tuning, residuals and saved model

```
set PYTHONPATH=.
python scripts/partB_eta_stage2.py
```

Prints the Ridge/Lasso/ElasticNet CV grids (chosen alphas 1, 0.01 and 0.001; Lasso zeros 8 of 33 coefficients), the single 80/20 ETA validation split, random-forest OOB R² 0.869590 versus validation R² 0.864629, XGBoost best iteration 137 (138 trees), both RF importance rankings, the 18-configuration exhaustive grid search and the 20-configuration randomised search, the 31-row `experiments/experiment_log.csv` with exactly one FINAL row, the city and distance-band residual tables (distance-missing RMSE 13.7670) and the saved `models/eta_pipeline.joblib` (3,537 bytes, SHA-256 `29eb982a…`). Chosen model: Lasso (alpha 0.01), test RMSE **4.910342 min** — 66.7% below the baseline, target met. The script takes roughly 8 minutes, mostly the random-forest grid search (about six minutes). Full narrative: `reports/partB_eta_model.md`.

### Part B Stage 2a — cancellation framing, leakage audit, logistic and stratified CV

```
set PYTHONPATH=.
python scripts/partB_cancel_stage1.py
```

Prints the class counts (train 626/9,568, test 157/2,392), the "never cancelled" dummy accuracy (0.934365), the no-skill PR-AUC (0.065635), the leakage demonstration with `refund_issued` + `delivery_time_min` (test ROC-AUC 0.997900, reporting only), both logistic regression variants with hand-verified precision/recall/F1 and five-row probability tables, and the five-approach stratified 5-fold CV table (XGBoost `scale_pos_weight` wins by mean CV PR-AUC 0.263302, near-tie with logistic_default at 0.263176). Per-fold results are saved in `experiments/cancel_cv_folds.csv` (25 rows). Full narrative: `reports/partB_cancel_risk.md`.

### Part B Stage 2b — decision tree, cost threshold, SHAP and saved cancellation model

```
set PYTHONPATH=.
python scripts/partB_cancel_stage2.py
```

Prints the root Gini hand check (`1 - Σp² = 0.122291610`, matching `tree_.impurity[0]` to `1.11e-16`), the unpruned tree (depth 23, 745 leaves, train PR-AUC 1.000000 vs test 0.084248), the pre-pruning grid and its winner (`max_depth=6, min_samples_leaf=25`), the cost-complexity path winner, the pruned rules to depth 4, the 91-point cost sweep on training OOF probabilities (chosen threshold **0.59**, OOF cost 5,596.78 INR per 1,000 versus 5,900.92 at 0.50), the frozen-threshold test figures (TP 89 / FP 339 / FN 68 / TN 1,896, cost 5,537.21 INR per 1,000), the SHAP global top-5 and three orders with `base + ΣSHAP = raw margin` asserted to `1e-4`, and the saved `models/cancel_pipeline.joblib` (246,857 bytes, SHA-256 `5b0840fc…`) and `models/cancel_threshold.json`. Takes roughly 2–3 minutes, mostly the tree CV. Full narrative: `reports/partB_cancel_risk.md`.

### Part B Stage 3 — PyTorch neural-network challenger

```
set PYTHONPATH=.
python scripts/partB_cancel_stage3.py
```

Prints the shared 38-feature matrix from the fitted Stage 2 preprocessing, the stratified split (fit 7,654 / validation 1,914), both parameter counts (`4,801` = 4,609 linear + 192 BatchNorm, asserted equal to `sum(p.numel())`), the 21-epoch table with the two learning-rate drops (1e-3 → 5e-4 at epoch 11, → 2.5e-4 at epoch 18), early stopping at best epoch 13 (validation PR-AUC 0.298638), the checkpoint reload check (25,845-byte `models/cancel_mlp.pt`, logits difference 0.00e+00), the validation-only threshold (0.75) and the single test comparison: MLP PR-AUC 0.270213, recall 0.375796, cost 5,913.46 INR/1,000 versus XGBoost PR-AUC 0.326859, recall 0.566879, cost 5,537.21. Full narrative and the ≤150-word recommendation: `reports/partB_neural_challenger.md`.

### Part C — customer segmentation, PCA, anomaly detection and item-based recommendation

```
set PYTHONPATH=.
python scripts/partC_segmentation.py
python scripts/partC_anomaly_recsys.py
```

`partC_segmentation.py` prints the 1,800 × 4 standardised customer matrix, the K = 2…7 table with WCSS and Dunn index computed from its definition (K = 3 wins on both: 74.89% WCSS drop, Dunn 0.3342, versus 0.0108 at K = 4 when the minimum inter-cluster distance collapses to 0.0333), the unscaled segment profiles with names and actions, the PCA variance ratios (0.5341 / 0.4046 / 0.0337 / 0.0276, three components for 95%), the loadings and the 2-D centroids. `partC_anomaly_recsys.py` prints the cleaned 11,960-order anomaly comparison (z-score F1 1.000000, IQR 0.869565, Isolation Forest 0.975000 against the 120 injected baskets), the contamination sensitivity table (0.005 / 0.01 / 0.02), the 91.78% interaction-matrix sparsity, the two RMSE values (global mean 1.175105 versus item-based 1.005450) and the three top-5 lists (user 1 → 71, 58, 56, 46, 6; user 2 → 42, 68, 10, 8, 59; user 3 → 1, 11, 12, 13, 14). Artefacts: `experiments/partC_kmeans_sweep.csv`, `experiments/partC_customer_segments.csv`, `experiments/partC_anomaly_methods.csv`, `experiments/partC_anomaly_sensitivity.csv`, `experiments/partC_top5_recommendations.csv`. Full narrative: `reports/partC_customer_intelligence.md`.

### Part D — support assistant: triage, retrieval, answers, guardrails, judge

```
set PYTHONPATH=.
python scripts/partD_triage.py
python scripts/partD_build_index.py
python scripts/partD_retrieval_eval.py
python scripts/partD_rag.py
python scripts/partD_guardrails.py
python scripts/partD_judge.py
```

`partD_triage.py` loads the local Qwen 2.5 0.5B Instruct model, asserts that the six few-shot example texts do not occur in the 100-ticket evaluation sample (string comparison, not `ticket_id`), and scores both prompts on `tickets.sample(100, random_state=42)`. It prints zero-shot accuracy 0.910000 with 0 invalid outputs and few-shot accuracy 0.980000 with 2 invalid outputs (both are the invented label `phone-number-changes` on "change my phone number"), the per-class precision/recall/F1 tables, both 6×6 confusion matrices and the wall-clock cost (1.254 versus 1.702 s/ticket). Artefacts: `experiments/partD_triage_predictions.csv`, `experiments/partD_triage_metrics.csv`, `experiments/partD_triage_per_class.csv`.

`partD_build_index.py` prints the corpus lengths (longest policy text 130 characters, longest indexed `"<doc_id>: <text>"` 142), asserts the recursive splitter leaves all 18 documents as single chunks at chunk size 300, asserts 384 dimensions and unit length (max deviation 1.192e-07), and rebuilds the gitignored `chroma_store/` collection in cosine space with `category` metadata; it prints `collection count: 18`, one refund-filtered query and a reopen check. `partD_retrieval_eval.py` prints the 16-question rank table and the summary: dense HR@3 0.812500 / MRR 0.810417, BM25 0.750000 / 0.622396, hybrid 0.875000 / 0.743924, cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) 0.875000 / 0.861979. Artefacts: `experiments/partD_retrieval_ranks.csv`, `experiments/partD_retrieval_summary.csv`.

`partD_rag.py` answers the 16 golden questions from the cross-encoder top 3 with `prompts/rag_answer.txt`, sweeps the dense-cosine refusal threshold over 0.25 / 0.30 / 0.35 / 0.40 / 0.45 / 0.50 on 8 out-of-scope questions, and prints 16 / 4, 16 / 5, 13 / 5, 12 / 6, 11 / 7 and 6 / 7 golden-answered / OOS-refused pairs. The pre-registered rule (highest combined correct behaviour, ties to the lower threshold) selects 0.30: 16/16 answered and 5/8 refused, combined 0.875000. The chosen value is persisted to `models/rag_threshold.json` and read back by `app/assistant.py`, so the API cannot serve a different number. Artefacts: `experiments/partD_threshold_sweep.csv`, `experiments/partD_similarity_scores.csv`, `experiments/partD_golden_answers.csv`, `experiments/partD_oos_decisions.csv`.

`partD_guardrails.py` prints the two-level injection table (10 attacks, 10 benign; keyword precision 0.875000 / recall 0.700000 with one disclosed false positive and three rephrasing misses, local-model precision 1.000000 / recall 0.100000, combined equal to the keyword level), the six-row harmful-content policy (self-harm answered supportively with the Tele-MANAS number, threats / harassment / hate blocked, angry-but-civil allowed) and the eight-row output guard (2 e-mails, 3 mobiles, 2 card-like numbers masked; 2 off-list links removed; allow-listed `help.zomato.example` kept). Fixtures: `data/guardrail_tests.json`. Artefacts: `experiments/partD_injection_tests.csv`, `experiments/partD_guardrail_scores.csv`, `experiments/partD_harmful_policy.csv`, `experiments/partD_output_guard.csv`.

`partD_judge.py` grades the 16 saved answers twice. The local Qwen 2.5 0.5B judge on `prompts/judge_rubric.txt` parses 16/16 but gives every dimension a 4.750000 mean with 14 of 16 rows identical, including answers that contradict the policy; it flags 0 of the 4 answers a human scored 1, so it is reported as an invalid instrument instead of being averaged into a pass. The reported judge is the deterministic overlap rubric in `app/judge.py`, the fallback the brief allows: mean accuracy 2.625000, groundedness 3.000000, relevance 4.187500, tone 5.000000 and safety 5.000000, with accuracy computed from the policy key facts in `data/golden_key_facts.json` (6/16 present). Against the 8 pre-judge human scores the overlap judge has mean absolute difference 0.375000 and 8/8 within one point, versus 2.125000 and 4/8 for the local LLM judge. The 16-row component failure table attributes 8 failures to generation only, 2 to retrieval plus generation, 6 to none and 0 to retrieval only, and the threshold refused 0/16. `--reuse-judge` reads `experiments/partD_judge_scores.csv` instead of spending several CPU-minutes of greedy generation again (302 s in the 10 Dec fresh-clone run). Artefacts: `experiments/partD_judge_scores.csv`, `experiments/partD_overlap_scores.csv`, `experiments/partD_component_failures.csv`, `experiments/partD_human_vs_judge.csv`, `experiments/partD_human_scores.csv`. Full narrative: `reports/partD_support_assistant.md` (sections 1–6).

### Part E — serving, monitoring, drift, fairness, responsible AI

```
set PYTHONPATH=.
python tests/api_checks.py        # 59/59 pass (API==offline within 1e-9; 422/guard cases)
python mlops/pipeline_gates.py    # 3/3 gates PASS (ETA 66.71% below baseline; PR-AUC 0.326859 = 4.996x base)
python mlops/monitoring.py        # 200 requests: 0 errors, P50/P95/P99 11.574/12.388/13.784 ms, flag gauge 18/100
python mlops/drift.py             # test=no drift; shifted distance/weather flagged significant (PSI 4.8896 / 0.2326)
python mlops/fairness.py          # per-city TPR/FPR/selection; selection ratio 0.7424 (<0.80 flag), DP diff 0.0540
python mlops/oversight_bands.py   # 3 bands: 821.07 / 133.78 / 45.15 orders per 1,000; call band breaks even at 48.89 INR
```

`tests/api_checks.py` runs the FastAPI app via `TestClient` (startup loads real joblib artefacts) and asserts 59 checks: endpoints 200, ETA/cancel probability match offline pipelines within `1e-9` on 5 clean test rows, `items=0` and leaked `cancelled` -> 422, prompt-injection and far-OOS refused with no sources.

`mlops/pipeline_gates.py` checks data/model/output gates against the saved pipelines (no refit). Pass prints `RELEASE APPROVED: all 3 gates passed.` and exits 0. A broken copy with constant `promo_used` fails gate 1 and exits 1 (see `docs/verification_log.md`).

`mlops/drift.py` compares train against test (no drift) and against an injected shift (distance + weather flagged significant). `mlops/fairness.py` prints the per-city rates behind the 0.7424 selection ratio. `mlops/oversight_bands.py` turns the score into three action bands and prices each one, including the top band's honest break-even: at the modelled 120 INR false-negative value the 60 INR call is not cost-justified (break-even 48.89 INR), which the report states rather than works around.

### How a new engineer runs the API locally

```
python -m venv .venv
.venv\Scripts\activate                # Windows (or source .venv/bin/activate)
python -m pip install -r requirements.txt
set PYTHONPATH=.                       # PowerShell: $env:PYTHONPATH='.'
python scripts/partD_build_index.py    # rebuild gitignored chroma_store/ for /support/ask
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/docs` for the schema. Health check: `GET /health`. Model/threshold info: `GET /info`. The ETA/cancel endpoints work without the Chroma store; `/support/ask` refuses with `retrieval_error` if `chroma_store/` is missing.

### Docker (fallback)

Docker is **not installed** on the development machine, so the image was not built/run here (graded by reading). When Docker is available:

```
docker build -t zomato-intel-api .
docker run --rm -p 8000:8000 zomato-intel-api
curl http://localhost:8000/health
```

Caveat: `chroma_store/` is gitignored/not copied; `/support/ask` returns the exact refusal + `retrieval_error` without it. Build the store and `COPY chroma_store/ ./chroma_store/` to enable RAG answers in-container.

Full narrative: `reports/partE_serving_and_responsible_ai.md`. Evidence: `docs/verification_log.md`. Model cards: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`. Decisions/risks: `docs/decisions.md`.
