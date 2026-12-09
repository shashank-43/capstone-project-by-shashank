# Model card — Cancellation-risk model

## Model details
- **Name:** `cancel_pipeline` (XGBoost pipeline, `scale_pos_weight`)
- **Version:** `cancel_pipeline@5b0840fc8ca2` (SHA-256 prefix of `models/cancel_pipeline.joblib`)
- **Type:** `sklearn` Pipeline = `FunctionTransformer(build_features)` + imputer/scaler/one-hot + `XGBClassifier` (`n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, scale_pos_weight=14.284345, random_state=42`)
- **Artifact:** `models/cancel_pipeline.joblib` (246,857 bytes). Threshold config: `models/cancel_threshold.json`.
- **Decision rule:** flag when `cancel_probability >= 0.59` (chosen by business-cost sweep on training OOF probabilities only; frozen before test).
- **Code:** `src/features.py`, `scripts/partB_cancel_stage1.py`, `scripts/partB_cancel_stage2.py`, `app/main.py`

## Intended use
- **Intended:** rank/flag placed orders that are at risk of cancellation so ops can take a cheap proactive action (e.g. confirmation call). Decision support, not an automated cancellation.
- **Not intended:** automatically cancelling orders, penalising customers/riders, or use outside this synthetic capstone.

## Training data
- Synthetic data (seed 2026). Train 9,568 rows / 626 cancelled (6.5426%); test 2,392 / 157 cancelled (6.5635%).
- Positive class = `cancelled == 1`. Post-outcome/leaky columns (`cancelled` target, `refund_issued`, `delivery_time_min`) are excluded by construction (and API rejects them with 422).

## Evaluation
### Overall (test, threshold 0.59)
| Metric | Value |
|---|---:|
| ROC-AUC | 0.793841 |
| PR-AUC | 0.326859 (4.996x the 0.0654 positive rate) |
| Precision / Recall / F1 | 0.207944 / 0.566879 / 0.304274 |
| Confusion (TN/FP/FN/TP) | 1896 / 339 / 68 / 89 |
| Business cost (FN=INR 120, FP=INR 15) | 5,537.21 INR per 1,000 orders (vs 5,625.00 at 0.50) |

OOF (train) chosen-threshold cost: 5,596.78 INR/1,000 (threshold selected on OOF only; test reported once).

### Per-city fairness slice (test, threshold 0.59)
| City | n | Actual + | TP | FP | FN | TN | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 18 | 75 | 15 | 410 | 0.179537 | 0.545455 | 0.154639 | 0.193548 |
| Delhi | 450 | 25 | 14 | 56 | 11 | 369 | 0.155556 | 0.560000 | 0.131765 | 0.200000 |
| Hyderabad | 426 | 29 | 18 | 54 | 11 | 343 | 0.169014 | 0.620690 | 0.136020 | 0.250000 |
| Mumbai | 525 | 29 | 18 | 92 | 11 | 404 | 0.209524 | 0.620690 | 0.185484 | 0.163636 |
| Pune | 473 | 41 | 21 | 62 | 20 | 370 | 0.175476 | 0.512195 | 0.143519 | 0.253012 |

Aggregate gaps: demographic parity difference 0.053968; equal-opportunity difference 0.108495; selection ratio 0.742424 (< 0.80 flag).

## Limitations
- Rare positive class (157 test positives total; 25-41 per city) makes per-city TPR/FPR noisy; gaps are a monitoring signal, not proof of unfairness.
- Probabilities are not calibrated as frequencies (scale_pos_weight inflates scores; mean OOF score ~0.34 vs 6.5% base rate). Use the cost-tuned threshold, not 0.5 as a probability meaning.
- Cost assumptions (FN INR 120, FP INR 15) are business inputs, not learned; changing them changes the threshold.
- Synthetic data; real cancellation drivers and fairness properties will differ.

## Ethical considerations
- False positives add friction (unneeded confirmation); false negatives waste dispatch. The threshold is a cost trade-off, not a moral optimum.
- Selection ratio 0.74 (<0.80) on Mumbai vs Delhi is a flag to investigate with more data; do not automate punitive actions from this score.
- Monitor per-city selection/TPR/FPR over time; a mitigation is per-group threshold calibration or a fairness-constrained retrain, traded off against overall cost and equalised-odds tension.
- No protected attributes are model inputs, but location (city) can correlate with sensitive attributes; keep the per-city audit in the release checklist.
