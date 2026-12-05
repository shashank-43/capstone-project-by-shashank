# Part B Stage 2 — Cancellation-Risk Classification

**Status (5 Dec 2026):** tasks 9–16 are complete and verified. Tasks 9–12 run in `scripts/partB_cancel_stage1.py`; tasks 13–16 run in `scripts/partB_cancel_stage2.py`. Both are run from the repository root with `set PYTHONPATH=.` and seed 42, and every number below is printed by one of them.

The test split is used for the reporting figures requested by tasks 9–11 (framing, leakage demonstration, logistic metrics), for the single frozen-threshold evaluation in section 14, and for the SHAP examples in section 15. No choice is made on the test split: the five-approach comparison and the tree pruning use stratified 5-fold CV on the training split, and the cost threshold uses training out-of-fold probabilities only.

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

## 13. Interpretable decision tree (Gini): unpruned vs pruned

A single `DecisionTreeClassifier(criterion="gini", random_state=42)` is fitted through the same leak-free pipeline as the models above (`build_features` → median/mode imputation + scaling + full one-hot). No class weight is used for the tree: the point of this section is to show overfitting and pruning, not to tune for imbalance.

**Root Gini hand check.** The root holds all 9,568 training rows, so its impurity needs no library call: `p1 = 626/9568 = 0.065426`, `p0 = 0.934574`, and

`Gini_root = 1 - (p0² + p1²) = 1 - (0.873427774 + 0.004280617) = 0.122291610`.

The script asserts that `tree_.impurity[0] = 0.122291610` differs from the hand value by less than `1e-9` (actual difference `1.11e-16`) and that the root's weighted sample count equals 9,568.

| tree | params | depth | leaves | train PR-AUC | test PR-AUC | gap (train − test) | gap change vs unpruned |
|---|---|---|---|---|---|---|---|
| unpruned | Gini, no limit | 23 | 745 | 1.000000 | 0.084248 | 0.915752 | 0.000000 |
| pre-pruned | `max_depth=6`, `min_samples_leaf=25` | 6 | 40 | 0.284250 | 0.219625 | 0.064625 | −0.851127 |
| ccp-pruned | `ccp_alpha=0.000364852539` | 7 | 27 | 0.294969 | 0.200229 | 0.094741 | −0.821011 |

The unpruned tree reaches a perfect training PR-AUC of 1.000000 — it has 745 leaves and can put every training cancellation in its own leaf — while test PR-AUC is only 0.084248, barely above the no-skill value of 0.065635. That 0.915752 gap is memorisation, not learning. Pruning removes it: the chosen pre-pruned tree cuts the gap to 0.064625.

**How pruning was chosen (training split only).**

- *Pre-pruning*: 18 combinations of `max_depth ∈ {2,3,4,5,6,None}` × `min_samples_leaf ∈ {1,10,25}`, each scored by the shared stratified 5-fold CV. Winner: `max_depth=6, min_samples_leaf=25`, mean CV PR-AUC 0.194811 ± 0.026637 (runner-up `max_depth=5, min_samples_leaf=25` at 0.189848). The unpruned setting (`None`, leaf 1) scored 0.081514, the worst row in the grid.
- *Post-pruning*: the cost-complexity path of the fully grown tree contains 194 positive `ccp_alpha` values; 12 spread across the path were scored with the same CV. Winner: `ccp_alpha = 0.000364852539`, CV PR-AUC 0.163347 ± 0.024066.
- The pre-pruned tree won on mean CV PR-AUC, so it is the tree shown. Test PR-AUC is reported for both, but the choice never used the test split.

**Pruned rules (truncated at depth 4 as requested).** Splits are on standardised numeric values because the shared preprocessing scales before the tree; that is harmless for a tree and keeps one code path for every model.

```text
|--- distance_km <= 1.5172
|   |--- payment_mode_cod <= 0.5000
|   |   |--- order_value_inr <= 0.0208
|   |   |   |--- rider_load <= 0.3612
|   |   |   |   |--- distance_x_heavy_rain <= 2.9917
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- distance_x_heavy_rain >  2.9917
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- rider_load >  0.3612
|   |   |   |   |--- distance_km <= 1.0156
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- distance_km >  1.0156
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |--- order_value_inr >  0.0208
|   |   |   |--- rider_load <= 1.0726
|   |   |   |   |--- promo_used <= 0.4439
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- promo_used >  0.4439
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- rider_load >  1.0726
|   |   |   |   |--- distance_x_heavy_rain <= 0.9460
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- distance_x_heavy_rain >  0.9460
|   |   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.5000
|   |   |--- rider_load <= 1.7839
|   |   |   |--- order_value_inr <= 0.0491
|   |   |   |   |--- distance_x_heavy_rain <= 2.9953
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- distance_x_heavy_rain >  2.9953
|   |   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.0491
|   |   |   |   |--- rider_load <= 0.3612
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- rider_load >  0.3612
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |--- rider_load >  1.7839
|   |   |   |--- order_value_inr <= -0.0693
|   |   |   |   |--- avg_prep_min <= -0.0244
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- avg_prep_min >  -0.0244
|   |   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.0693
|   |   |   |   |--- class: 1
|--- distance_km >  1.5172
|   |--- rider_load <= 0.3612
|   |   |--- payment_mode_cod <= 0.5000
|   |   |   |--- order_value_inr <= -0.0013
|   |   |   |   |--- price_tier <= -0.5559
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- price_tier >  -0.5559
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- order_value_inr >  -0.0013
|   |   |   |   |--- hour_cos <= 0.6083
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- hour_cos >  0.6083
|   |   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.5000
|   |   |   |--- order_value_inr <= -0.1592
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.1592
|   |   |   |   |--- distance_km <= 1.9690
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- distance_km >  1.9690
|   |   |   |   |   |--- class: 0
|   |--- rider_load >  0.3612
|   |   |--- order_value_inr <= -0.2683
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.2683
|   |   |   |--- cuisine_Pizza <= 0.5000
|   |   |   |   |--- hour_sin <= 1.0929
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- hour_sin >  1.0929
|   |   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.5000
|   |   |   |   |--- class: 0
```

The first split is distance: the shortest trips separate first, then cash-on-delivery payment and order value, then rider load. This is the readable story a tree offers, but its test PR-AUC (0.219625, one test estimate) is below the XGBoost CV figure (0.263302, training-split CV mean) — the two numbers come from different protocols and must not be compared as if they were one test. The tree is the interpretability exhibit, not the chosen model.

## 14. Cost-sensitive threshold sweep (training out-of-fold probabilities only)

The chosen model is `xgboost_scale_pos_weight` with exactly the Stage 2a configuration (`n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, scale_pos_weight = 8942/626 = 14.284345`, seed 42). Its out-of-fold probabilities come from `cross_val_predict` over the same shared `StratifiedKFold(5, shuffle=True, seed 42)`: each of the 9,568 training rows is scored by a model that never saw that row, and every row is scored exactly once. The sweep is therefore honest — no row is used to both fit and tune.

9,566 of the 9,568 OOF probabilities are distinct (only two pairs tie) and the mean is 0.341827, far above the 6.54% class rate. `scale_pos_weight` inflates the scores, so 0.5 is **not** a neutral boundary here; the probabilities should be read as relative risk, not as calibrated cancellation frequencies. That is exactly why the threshold has to be chosen by cost rather than kept at 0.5.

Pooled OOF PR-AUC is 0.253669; the Stage 2a per-fold mean was 0.263302. These are different aggregations of the same folds (pooling all 9,568 validation predictions in one PR curve versus averaging five fold-level PR curves), so they are not expected to match.

**Cost.** For a threshold `t`, `FN = #(cancelled with p < t)`, `FP = #(completed with p >= t)`, and

`cost_per_1,000 = (120·FN + 15·FP) / n · 1,000` INR.

The script computes that formula twice — from the confusion cells and row-by-row as `mean(per-order cost) × 1000` — and asserts the two agree within `1e-9`.

| threshold | TP | FP | FN | TN | precision | recall | F1 | cost (INR/1,000) |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 622 | 8,688 | 4 | 254 | 0.066810 | 0.993610 | 0.125201 | 13,670.57 |
| 0.20 | 573 | 5,795 | 53 | 3,147 | 0.089981 | 0.915335 | 0.163855 | 9,749.69 |
| 0.40 | 470 | 2,881 | 156 | 6,061 | 0.140257 | 0.750799 | 0.236359 | 6,473.14 |
| 0.50 | 402 | 1,972 | 224 | 6,970 | 0.169334 | 0.642173 | 0.268000 | 5,900.92 |
| **0.59 (chosen)** | **337** | **1,258** | **289** | **7,684** | **0.211285** | **0.538339** | **0.303467** | **5,596.78** |
| 0.70 | 227 | 603 | 399 | 8,339 | 0.273494 | 0.362620 | 0.311813 | 5,949.52 |
| 0.90 | 30 | 23 | 596 | 8,919 | 0.566038 | 0.047923 | 0.088365 | 7,510.97 |

All 91 rows are in `experiments/cancel_threshold_sweep.csv`. The minimum is unique (no tie on this grid), so the stated tie-break (lowest threshold) was not needed. The two ends are the two classic failure modes priced in rupees: at 0.05 the model flags almost everything (8,688 false alarms) and pays for confirmation calls; at 0.90 it is precise but misses 596 of 626 cancellations, and each miss costs 8× a false alarm.

Moving from 0.50 to 0.59 lowers the OOF cost from **5,900.92** to **5,596.78** INR per 1,000 orders — a saving of 304.14 INR per 1,000 (5.15%) — while recall falls from 0.642 to 0.538. The arithmetic behind that single number: 714 fewer false alarms (1,972 → 1,258) save 714 × 15 = 10,710 INR, while 65 more missed cancellations (224 → 289) cost 65 × 120 = 7,800 INR; the 2,910 INR net over 9,568 rows is 304.14 per 1,000.

**Frozen threshold applied to test.** The model is refit on all 9,568 training rows and 0.59 is applied unchanged — no test row influenced the value.

| threshold | TP | FP | FN | TN | precision | recall | F1 | cost (INR/1,000) |
|---|---|---|---|---|---|---|---|---|
| **0.59 (chosen)** | **89** | **339** | **68** | **1,896** | **0.207944** | **0.566879** | **0.304274** | **5,537.21** |
| 0.50 | 106 | 489 | 51 | 1,746 | 0.178151 | 0.675159 | 0.281915 | 5,625.00 |

Hand check at 0.50 on test: `(120·51 + 15·489)/2,392·1,000 = (6,120 + 7,335)/2,392·1,000 = 13,455/2,392·1,000 = 5,625.00`, which matches the script to the last digit.

**Honest reading.** The tuned threshold wins on test too, but by only 87.79 INR per 1,000 (1.56%), not the 5.15% the OOF estimate promised, and it does so with a different FP/FN mix than OOF. The OOF curve is flat near the minimum (0.58 → 5,629.70; 0.59 → 5,596.78; 0.60 → 5,618.73), so neighbouring thresholds are statistically indistinguishable; on 2,392 test rows with 157 positives, a couple of dozen orders moving across the boundary changes the total materially. The defensible claim is: cost-based tuning finds a sensible operating point around 0.55–0.62, and 0.59 is the value stored and frozen, with both the protocol and the uncertainty stated. Test ROC-AUC 0.793841 and PR-AUC 0.326859 are reported for completeness only.

## 15. SHAP explanations for the chosen XGBoost model

`shap.TreeExplainer` is fitted to the XGBoost model inside the saved pipeline and applied to the transformed test matrix (2,392 × 38), so each contribution refers to a model input, not to a raw CSV column. Values are on the **raw-margin** (log-odds) scale; `p = sigmoid(margin)`.

Additivity is asserted in code, and the explainer is cross-checked against XGBoost's own API:

| check | value |
|---|---|
| SHAP base margin (`expected_value`) | 0.044631097 |
| XGBoost native `pred_contribs` bias | 0.044631097 (difference 0.00e+00) |
| native leaf contributions vs `predict(..., output_margin=True)`, max abs | 1.91e-06 |

Probability space is not additive (the sigmoid is nonlinear), so the check must be done on the margin. For each of the three orders below, `base + Σ SHAP = raw margin` holds within `1e-4` (`1.45e-07`, `9.31e-08`, `1.34e-06`).

**Global importance — top 5 by mean |SHAP| on the test split**

| feature | mean abs SHAP | mean SHAP |
|---|---|---|
| rider_load | 0.460187 | −0.158916 |
| distance_km | 0.431019 | −0.160430 |
| order_value_inr | 0.429340 | −0.167045 |
| payment_mode_cod | 0.425315 | −0.100655 |
| promo_used | 0.225930 | −0.041237 |

`mean |SHAP|` is the average size of a feature's effect; the signed mean is negative for all five because 93.4% of test orders are completed, so on average these features push risk down. The top four features are the same ones the pruned tree splits on first (distance, payment mode, order value, rider load) — two different model families agree on what matters, which is a useful sanity check.

**Three test orders (highest, median, lowest predicted risk).** "Value" is the preprocessed (standardised or one-hot) input the model actually saw.

*Highest risk — order 107570, p = 0.944150, actually cancelled.* 10.66 km trip, heavy rain, cash on delivery, ₹1,353, rider already on 3 orders.

| feature | SHAP | value |
|---|---|---|
| distance_x_heavy_rain | +0.809520 | 7.636733 |
| distance_km | +0.741160 | 2.400471 |
| payment_mode_cod | +0.537215 | 1.000000 |
| order_value_inr | +0.311584 | 0.124021 |
| rider_load | +0.236048 | 0.716870 |

Base 0.044631097 + Σ SHAP 2.782982349 = 2.827613447 vs raw margin 2.827613592 (difference 1.45e-07). Plain language: *a long trip in heavy rain paid cash-on-delivery, with the rider already loaded, is the model's highest-risk test order — the rain-distance interaction and raw distance dominate, and it did cancel.*

*Median risk — order 107654, p = 0.287219, completed.* 2.44 km trip, clear weather, card, ₹1,017, rider on 2 orders.

| feature | SHAP | value |
|---|---|---|
| distance_km | −0.466876 | −0.631165 |
| payment_mode_cod | −0.386365 | 0.000000 |
| promo_used | +0.117863 | −0.650193 |
| distance_x_heavy_rain | −0.113697 | −0.235536 |
| order_value_inr | −0.109301 | −0.000039 |

Base 0.044631097 + Σ SHAP −0.953559816 = −0.908928718 vs raw margin −0.908928812 (difference 9.31e-08). Plain language: *a short trip paid by card gives none of the high-risk ingredients, so not using a promo and shipping from Mumbai add a little risk but nowhere near the 0.59 threshold.*

*Lowest risk — order 104266, p = 0.017255, completed.* Distance missing (imputed at the training median), wallet, ₹919, rider load 0, quoted prep 30.8 min.

| feature | SHAP | value |
|---|---|---|
| rider_load | −1.138520 | −1.417234 |
| avg_prep_min | −0.862967 | 2.436341 |
| promo_used | −0.599208 | 1.538005 |
| distance_km | −0.476168 | −0.218095 |
| restaurant_freq | −0.376127 | −1.761993 |

Base 0.044631097 + Σ SHAP −4.086853981 = −4.042222884 vs raw margin −4.042221546 (difference 1.34e-06). Plain language: *an idle rider and a restaurant with a long average prep time pull the score to the floor — 0.017, the lowest in the test split — even though the order's own quoted prep (30.8 min) adds only +0.119.*

Two cautions: SHAP explains this model's decisions, not causal effects (a promo being used does not *cause* fewer cancellations), and a large negative contribution from `avg_prep_min` shows the model can learn a direction that a human would not assume — worth checking before anyone acts on it operationally.

## 16. Saved artefacts and how to use them

| artefact | size | content |
|---|---|---|
| `models/cancel_pipeline.joblib` | 246,857 bytes (241.1 KiB, well under 25 MB) | `build_features` (with the training frequency table inside) → imputer + scaler + one-hot → fitted XGBoost. SHA-256 `5b0840fc8ca2ea7cda95da5e6e90f4b3ce4c77f6b8dcfd57de4a77ad839c4915`. |
| `models/cancel_threshold.json` | 1,782 bytes | chosen threshold 0.59, costs, criterion, tie-break, OOF and test metrics at 0.59 and 0.5, XGBoost params, `data_version`, pipeline SHA-256. |
| `experiments/cancel_threshold_sweep.csv` | 91 rows | every threshold 0.05–0.95 with TP/FP/FN/TN, precision, recall, F1 and cost per 1,000. |

The reload check loads the file from disk and compares probabilities with the in-memory model: maximum absolute difference `0.00e+00`.

Serving contract: the pipeline expects the raw order columns (the same frame as `data/test.csv`) because `build_features` is its first step; call `predict_proba(...)[:, 1]` and flag when `p >= 0.59`.

```python
import json, joblib

pipe = joblib.load("models/cancel_pipeline.joblib")
config = json.load(open("models/cancel_threshold.json", encoding="utf-8"))
p_cancelled = pipe.predict_proba(order_frame)[:, 1]
flagged = p_cancelled >= config["chosen_threshold"]
```

`experiments/cancel_threshold_sweep.csv` and `models/cancel_threshold.json` were produced by `scripts/partB_cancel_stage2.py`, which also prints sections 13–16 of this report.
