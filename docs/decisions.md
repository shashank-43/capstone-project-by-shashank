# Decision log — Zomato Order Intelligence Platform

Each record captures context, the decision, and its consequence/trade-off.

## D1 — ETA model: Lasso over tree ensembles
- **Date:** 2026-12-03 (Part B Stage 1b)
- **Context:** Baseline test RMSE 14.749624 min (train mean). Linear/Ridge/Lasso/ElasticNet, KNN, random forest, and XGBoost were compared by 5-fold CV on the 9,568-row train split (seed 42). Tree families reached CV RMSE ~4.90-5.27; linear family ~4.782-4.784.
- **Decision:** Select `Lasso(alpha=0.01)` (lowest mean CV RMSE 4.782431) as the served ETA model. One 80/20 validation split was used for RF OOB/XGBoost early stopping; test split used once for the final row.
- **Consequence:** Test RMSE 4.910342 min (66.7% below baseline, passes >=30%). Model is 3.5 KB, fast, and explainable (8 zeroed coefficients). Trade-off: the top linear variants are statistically indistinguishable (gap << fold std); the choice is deterministic by rule but not a large win. Trees were not selected because the generator is near-linear and they added variance, not signal.

## D2 — Cancellation model: XGBoost (scale_pos_weight) over MLP / others
- **Date:** 2026-12-05 (Part B Stage 2/3)
- **Context:** Cancellation is rare (6.54% train). Compared logistic (default/balanced/SMOTE-in-fold), balanced random forest, XGBoost scale_pos_weight, and a PyTorch MLP challenger (4,801 params, early stopping). Business costs FN=INR 120, FP=INR 15.
- **Decision:** Serve XGBoost `scale_pos_weight=14.284345` (mean CV PR-AUC 0.263302, best by rule) with a cost-tuned threshold 0.59 (OOF sweep). Do not serve the MLP.
- **Consequence:** Test PR-AUC 0.326859 (4.996x positive rate), recall 0.566879, cost 5,537.21 INR/1,000 at 0.59. MLP got PR-AUC 0.270213, recall 0.375796, cost 5,913.46 INR/1,000 (worse on the business metric). Trade-off: XGBoost probabilities are not calibrated (inflated by scale_pos_weight); threshold is required. The CV PR-AUC gap over logistic_default was a near-tie (0.000126 << fold std) — XGBoost was preferred because it responds well to cost-threshold tuning and gave better test cost.

## D3 — Cost threshold 0.59 (not 0.5)
- **Date:** 2026-12-05 (Part B Stage 2b)
- **Context:** Default 0.5 is arbitrary under class imbalance and asymmetric costs (FN 8x FP). scale_pos_weight pushes scores upward (mean OOF 0.342).
- **Decision:** Sweep 0.05-0.95 on training OOF probabilities only; pick threshold minimising (120*FN + 15*FP)/n. Chosen 0.59 (OOF cost 5,596.78 INR/1,000). Test evaluated once at frozen 0.59.
- **Consequence:** Test cost 5,537.21 vs 5,625.00 at 0.5 (saves 87.79 INR/1,000 on test; OOF saving 304.14). Trade-off: recall drops 0.675 -> 0.567 vs 0.5; fewer false alarms but more missed cancellations. OOF cost curve is flat near 0.55-0.62, so the exact value is uncertain on 157 test positives.

## D4 — RAG refusal threshold 0.30 (dense cosine) with known OOS leak
- **Date:** 2026-12-07 (Part D task 4)
- **Context:** The assistant must refuse out-of-scope questions. Cross-encoder scores are ranking scores (not calibrated); dense cosine (`1 - distance` on cosine Chroma) is thresholdable. Swept 0.25-0.50 on 16 golden + 8 OOS.
- **Decision:** Use dense cosine threshold 0.30 (highest combined correct behaviour, tie -> lower). Persist in `models/rag_threshold.json`; `app/assistant.py` reads it.
- **Consequence:** 16/16 golden answered, 5/8 OOS refused (combined 0.875). Trade-off: 3 near-domain OOS leaked (London 0.379, flight refund 0.509, scheduling 0.419) because they are semantically close to policy text. This is documented as a limitation; the OOS set was not relabelled to improve the number.

## D5 — API serves saved artefacts; no refit / no leakage at boundary
- **Date:** 2026-12-08 (Part E unit 1)
- **Context:** Training-serving skew and feature leakage are common silent failures.
- **Decision:** Load joblib pipelines once at startup and compute predictions via `pipeline.predict`/`predict_proba` (build_features is inside the pipeline). Request schema uses `extra="forbid"` and rejects post-outcome fields (`cancelled`, `refund_issued`, `delivery_time_min`) with 422. Model version = SHA-256 prefix of the loaded file.
- **Consequence:** API answers match offline pipelines within 1e-9 (59 API checks pass). Trade-off: missing `weather` is rejected (422) rather than imputed, because the API cannot guess intent; offline evaluation could impute.

# Risk register

| Risk | Impact | Likelihood | Mitigation / owner action |
|---|---|---|---|
| Training-serving skew (feature logic diverges) | Wrong predictions silently | Medium | `build_features` inside saved pipeline; `tests/api_checks.py` asserts API==offline within 1e-9. |
| Post-outcome leakage at serving | Inflated/invalid predictions | Medium | Pydantic `extra="forbid"` + explicit schema; 422 on leaked fields. |
| Data drift (distance/weather shift) | Degraded ETA/cancel quality | Medium | `mlops/drift.py` KS+PSI; PSI>0.2 flagged significant (shifted distance/weather detected). Monitor in production. |
| Rare-class / small-slice fairness noise | Misread per-city fairness | High | Per-city audit reported with counts; selection ratio 0.74 flagged (<0.80). Do not automate punitive action; gather more data. |
| RAG near-OOS leak (threshold 0.30) | Wrong/confident off-policy answers | Medium | Dense-cosine guard + refusal string; 3 known leaks documented; review OOS misses, consider richer corpus or second-stage classifier. |
| Weak local guard model (0.5B) | Missed injections/harmful text | Medium | Keyword L1 OR model L2; L2 recall low (0.10) disclosed. Keep deterministic rules; upgrade model for production. |
| Docker not available locally | Packaging unverified by build | Certain (local) | Dockerfile/.dockerignore graded by reading; local Uvicorn/TestClient used as fallback; chroma_store gitignored (RAG refuses gracefully). |
| Synthetic data overconfidence | Metrics do not transfer to real data | High | Model cards state synthetic origin; re-train/validate before real use. |
