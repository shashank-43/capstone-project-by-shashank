# Part B Stage 2 — Cancellation-Risk Classification

**Status (4 Dec 2026):** tasks 9–12 are complete and verified by `scripts/partB_cancel_stage1.py` (run from the repository root with `set PYTHONPATH=.` and seed 42). Tasks 13–16 (interpretable tree + pruning + root Gini, cost threshold sweep, SHAP additivity, saved pipeline and threshold file) are scheduled for 5 Dec 2026 in `scripts/partB_cancel_stage2.py`; this report will be extended in place.

Every number below is printed by the script. The test split is used only for the reporting figures requested by tasks 9–11 (framing, leakage demonstration, logistic metrics). No model choice is made on the test split: the five-approach comparison uses stratified 5-fold CV on the training split only.

---

## 9. Framing and imbalance

Positive class = `cancelled` (1 = cancelled, 0 = completed). The class is rare, so a high-accuracy model can still be useless.

| split | rows | cancelled | completed | cancelled rate |
|---|---|---|---|---|
| train | 9,568 | 626 | 8,942 | 0.065426 (6.54%) |
| test | 2,392 | 157 | 2,235 | 0.065635 (6.56%) |

**Business costs (used in Stage 2b threshold tuning):** false negative = INR 120 (missed cancellation → wasted rider dispatch). False positive = INR 15 (flagged a completed order → one proactive confirmation call). A false negative is 8× more expensive than a false positive.

| baseline | value |
|---|---|
| "never cancelled" dummy (constant 0) — test accuracy | 0.934365 (= 2,235 / 2,392) |
| no-skill PR-AUC (constant probability = train positive rate 0.065426) | 0.065635 (= test positive rate) |

Accuracy is misleading here because a model that predicts "never cancelled" for every order scores 93.4% without learning anything about cancellations. ROC-AUC is also a poor headline metric because the large completed-order class makes it easy to look good while still missing most cancellations; PR-AUC is preferred because it measures precision and recall on the rare cancelled class that the business actually pays to catch.

## 10. Leakage audit with evidence

A plain logistic regression was trained once with two post-outcome columns added to the leak-free feature set: `refund_issued` and `delivery_time_min`.

| model | test ROC-AUC | test PR-AUC | status |
|---|---|---|---|
| Logistic regression + `refund_issued` + `delivery_time_min` | 0.997900 | 0.963285 | **reporting figure only — not a candidate** |

The numbers are near-perfect because `refund_issued` is written only after a cancellation (in this dataset it is a perfect post-outcome marker) and `delivery_time_min` is observed only after delivery. Neither value exists at order time, when the risk score is needed. A model that depends on them cannot be used in production no matter how high its AUC, so both are removed and every model below uses only the leak-free feature set.

### Cancellation leakage register

| column | available at order time? | decision | reason |
|---|---|---|---|
| `cancelled` | No | excluded | The target itself; a cancellation is decided after the order is placed. |
| `refund_issued` | No | excluded | Written only after a cancellation; in this dataset it is a perfect leak. |
| `delivery_time_min` | No | excluded | Observed only after delivery, so unavailable when the risk score is needed. |
| `prep_time_min` | Yes | kept | The kitchen's quoted prep time is known when the order is accepted. |
| `rider_load` | Yes | kept | The rider's already-assigned order count is known at dispatch time. |
| `order_id` | Yes | excluded | Identifier, not a predictor; would memorise orders. |
| `customer_id` | Yes | excluded | Identifier; the rating-panel user_id belongs to a different id space. |
| `is_value_outlier` | Yes | excluded | Audit flag derived from `order_value_inr`; redundant with the raw value. |

`prep_time_min` and `rider_load` are kept for the same reason as in the ETA model: both are known at dispatch/accept time. The serving feature list in Part E must follow this same register.

## 11. Logistic regression (default and class-weighted)

Both models use the same leak-free pipeline (`build_features` → median/mode imputation + standard scaling + one-hot with `drop="first"` → logistic regression, `max_iter=2000`, seed 42). The balanced weights come from inverse class frequency: `w0 = n/(2*n0) = 0.535003`, `w1 = n/(2*n1) = 7.642173`, ratio `w1/w0 = n0/n1 = 14.284345`.

### Confusion matrices and metrics at threshold 0.5 (test split, reporting only)

| approach | TP | FP | FN | TN | precision | recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| default | 13 | 8 | 144 | 2,227 | 0.619048 | 0.082803 | 0.146067 | 0.805110 | 0.340203 |
| class_weight = balanced | 113 | 576 | 44 | 1,659 | 0.164006 | 0.719745 | 0.267139 | 0.808424 | 0.339206 |

### Hand check (computed from confusion cells in code)

The script asserts each hand value equals the library value within `1e-12`.

Default: `precision = TP/(TP+FP) = 13/(13+8) = 0.619048`; `recall = TP/(TP+FN) = 13/(13+144) = 0.082803`; `F1 = 2*P*R/(P+R) = 0.146067`.  
Balanced: `precision = 113/(113+576) = 0.164006`; `recall = 113/(113+44) = 0.719745`; `F1 = 0.267139`.

The trade-off is the point: the default model is conservative (high precision, catches only 13 of 157 cancellations). The balanced model catches 113 of 157 cancellations but flags 576 completed orders. Which one is better depends on the INR 120 / INR 15 business cost — that is resolved by the cost sweep in Stage 2b, not by accuracy.

### Five test orders — class prediction vs predicted probability

Class prediction is `p_cancelled >= 0.5`; the probability carries the actual risk ranking.

**Default logistic**

| order_id | p_cancelled | predicted class | actual cancelled |
|---|---|---|---|
| 100376 | 0.020309 | 0 | 0 |
| 105045 | 0.189598 | 0 | 0 |
| 105272 | 0.011370 | 0 | 0 |
| 104708 | 0.007229 | 0 | 0 |
| 101619 | 0.530181 | 1 | 1 |

**Class-weighted logistic (same five orders)**

| order_id | p_cancelled | predicted class | actual cancelled |
|---|---|---|---|
| 100376 | 0.191509 | 0 | 0 |
| 105045 | 0.777325 | 1 | 0 |
| 105272 | 0.132658 | 0 | 0 |
| 104708 | 0.093413 | 0 | 0 |
| 101619 | 0.938902 | 1 | 1 |

The same five orders show the difference: order 101619 is correctly flagged by both models but with very different confidence (0.53 vs 0.94); order 105045 is a completed order whose probability jumps from 0.19 to 0.78 under class weighting, so it crosses the 0.5 boundary and becomes a false positive. The class label throws this information away; the probability is what the threshold/cost sweep will use.

## 12. Resampling inside the validation loop (stratified 5-fold CV)

Protocol: one shared `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split object is passed to every approach. The same five fold boundaries are used for all five models. All metrics below are means over those five validation folds on the training split only; the test split is not used.

Oversampling is done only inside each training fold via `imblearn.pipeline.Pipeline` (`FunctionTransformer(build_features) → preprocessor → SMOTE(random_state=42) → LogisticRegression`). The validation fold is never resampled, and the test split is never resampled. A plain sklearn `Pipeline` would reject a sampler, which is why the imblearn pipeline is required.

Five approaches:
- (a) logistic regression, default (`class_weight=None`)
- (b) logistic regression, `class_weight="balanced"` (inverse class frequency)
- (c) logistic regression + SMOTE inside each training fold (imblearn pipeline)
- (d) random forest, `class_weight="balanced"` (`n_estimators=300, min_samples_leaf=2`)
- (e) XGBoost, `scale_pos_weight = n0/n1 = 8942/626 = 14.284345` (`n_estimators=200, max_depth=3, learning_rate=0.05`)

| approach | precision (mean) | recall (mean) | F1 (mean) | PR-AUC (mean) | PR-AUC fold std | ROC-AUC (mean) |
|---|---|---|---|---|---|---|
| xgboost_scale_pos_weight | 0.169199 | 0.642197 | 0.267704 | 0.263302 | 0.023816 | 0.780228 |
| logistic_default | 0.475251 | 0.047898 | 0.086526 | 0.263176 | 0.034832 | 0.779033 |
| random_forest_balanced | 0.339275 | 0.202946 | 0.253287 | 0.251944 | 0.029925 | 0.767355 |
| logistic_smote_inside_fold | 0.154906 | 0.688597 | 0.252831 | 0.251219 | 0.031606 | 0.774980 |
| logistic_balanced | 0.152771 | 0.683759 | 0.249651 | 0.250724 | 0.029917 | 0.776677 |

**Selection rule:** highest mean CV PR-AUC. **Chosen approach: `xgboost_scale_pos_weight`** (mean PR-AUC 0.263302, fold std 0.023816).

**Near-tie (reported honestly):** the runner-up is `logistic_default` at 0.263176. The gap is 0.000126, which is far smaller than the best model's fold standard deviation (0.023816) and also smaller than the runner-up's own fold std (0.034832). This is a near-tie — the two models rank cancellations about equally well on average, and the ordering could flip on a different fold sample. I still pick XGBoost by the stated criterion (highest mean CV PR-AUC). The practical difference will show up in Stage 2b: logistic_default's 0.5-threshold recall is only 0.048, while XGBoost/weighted models produce probabilities that can be threshold-tuned against the INR 120/15 cost.

Note also that SMOTE and class weighting give almost the same CV profile (PR-AUC ~0.251, recall ~0.68–0.69 at threshold 0.5) — both mainly move the decision boundary rather than improving ranking. The per-fold metrics are saved in `experiments/cancel_cv_folds.csv` (25 rows = 5 approaches × 5 folds).

## 13–16. Pending (5 Dec, Stage 2b)

- Decision tree (Gini) no depth limit vs pruned version; train/test PR-AUC gap; root Gini hand check (`1 - Σp²`, assert within 1e-9); pruned rules printed (depth ≤ 4).
- Cost threshold sweep 0.05–0.95 on training OOF probabilities for the chosen model; expected cost `(120*FN + 15*FP)/n` scaled to INR per 1,000 orders; fixed threshold applied to test.
- SHAP (tree explainer) for the chosen tree-based model: global top-5 mean |SHAP|; three test orders (highest / median / lowest risk) with base + ΣSHAP = raw margin within 1e-4; one plain-language sentence per order.
- Save `models/cancel_pipeline.joblib` (<25 MB) and `models/cancel_threshold.json`.
