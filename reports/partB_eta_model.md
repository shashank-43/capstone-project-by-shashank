# Part B Stage 1 — Delivery-Time (ETA) Regression

**Status (3 Dec 2026):** Part B Stage 1 is complete. Sections 1–5 were produced by `scripts/partB_eta_stage1.py` on 2 Dec; sections 6–10 by `scripts/partB_eta_stage2.py` on 3 Dec. Every number below was printed by those scripts, which run from the repository root with `set PYTHONPATH=.` and seed 42.

---

## 1. Framing and baseline

| item | value |
|---|---|
| target | `delivery_time_min` (minutes) |
| task | regression |
| success metric | RMSE in minutes (not MAE, not R²) |
| training rows | 9,568 |
| test rows | 2,392 |
| baseline | predict the training-set mean (53.916607 min) for every order |
| baseline **test** RMSE | **14.749624 min** |
| success target | final test RMSE ≤ 0.70 × 14.749624 = **10.324737 min** |

The baseline test figure is **reporting only**: it is not a model choice and nothing is selected using the test split. The 30% improvement requirement is checked once, at the very end, against the chosen model's single test evaluation.

Early evidence that the target is reachable: a plain linear fit with no regularisation has a **5-fold training CV RMSE of 4.784056 ± 0.141785 min**, about 68% below baseline. That is a training-set figure, not the final test figure.

## 2. Feature engineering and leakage register

`src/features.py::build_features(df, freq_counts)` is a pure DataFrame-to-DataFrame function. It becomes the first step of **every** saved pipeline:

```python
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
```

The frequency counts are `train["restaurant_id"].value_counts().to_dict()`, computed **once on the training set**. They use no target, so computing them once over the whole training split is safe; unseen restaurant ids map to 0. The counts travel inside the pickled pipeline and are never recomputed from request data, which keeps training and serving identical.

`build_features` adds 12 columns to the 17 input columns:

| transformation | columns added | note |
|---|---|---|
| restaurant join | `cuisine`, `rating`, `avg_prep_min`, `price_tier` | static lookup from `restaurants.csv` |
| time of day | `hour`, `is_peak_hour`, `hour_sin`, `hour_cos` | peak = 19–21 inclusive; sin/cos avoid the 23→0 wrap |
| training frequency encoding | `restaurant_freq` | absent id → 0 |
| interactions | `distance_x_rain`, `distance_x_heavy_rain` | rain costs more on long trips |
| binning | `distance_band` | short ≤ 3 km, medium 3–7 km, long > 7 km, `missing` for absent distance |

The following `ColumnTransformer` imputes (median for numeric, most-frequent for categorical), scales numeric, and one-hot encodes categorical with `handle_unknown="ignore"`. All of its statistics are fitted **inside each training fold**; no statistic is ever fitted on the test split.

### Leakage register

| column | known at estimate time? | decision | reason |
|---|---|---|---|
| `order_id` | yes | excluded | Identifier, not a predictor; would memorise order numbers. |
| `customer_id` | yes | excluded | Identifier; the rating-panel `user_id` is a different id space. |
| `order_ts` | yes | transformed | Only hour-derived features are kept; the raw string is not a model input. |
| `cancelled` | no | excluded | Outcome decided after delivery; using it would leak the future. |
| `refund_issued` | no | excluded | Recorded after the outcome; deliberately leaky in the generator. |
| `delivery_time_min` | no | excluded | The regression target itself. |
| `is_value_outlier` | yes | excluded | Audit flag derived from `order_value_inr`; redundant with the raw value. |
| `prep_time_min` | **yes** | **kept** | The kitchen's quoted prep time is known when the ETA is shown. |
| `rider_load` | **yes** | **kept** | The rider's already-assigned order count is known at dispatch time. |

`prep_time_min` and `rider_load` both influence the generator's ETA, so excluding them would be over-cautious and would throw away real signal: in a live system both values are available at the moment the promised arrival time is displayed. The serving API therefore accepts both fields. By contrast `cancelled` and `refund_issued` are outcomes — `refund_issued` is explicitly described as leaky in the generator — and `delivery_time_min` is the label. Their exclusion is enforced structurally, not by discipline: the `ColumnTransformer` selects only the named feature lists above.

## 3. Linear design matrix has full rank

For the linear family, `OneHotEncoder(drop="first")`, `verbose_feature_names_out=False`:

```
build_features: 17 input columns -> 29 columns
numeric (16) + categorical (5): design matrix shape (9568, 33)
np.linalg.matrix_rank([1, X]) = 34   |   X.shape[1] + 1 = 34
```

The equality is asserted in code. Dropping one level per categorical variable is what makes the design matrix plus intercept full rank; keeping every dummy would make the dummies sum to the intercept column and produce a singular fit with arbitrary coefficients. Trees keep the full one-hot encoding because they do not solve a linear system and are not harmed by the redundancy.

## 4. Linear regression and KNN k selection

Protocol: 5-fold `KFold(n_splits=5, shuffle=True, random_state=42)` on the training split, scored by `neg_root_mean_squared_error`; no test data involved.

| model | CV RMSE mean | CV RMSE std |
|---|---|---|
| LinearRegression | 4.784056 | 0.141785 |

Linear folds: `[4.7765, 5.0379, 4.6911, 4.6190, 4.7958]`.

KNN uses the same scaled pipeline (scaling matters here: unscaled distance columns would dominate the Euclidean neighbourhood). Odd k from 3 to 31:

| k | CV RMSE mean | CV RMSE std |
|---|---|---|
| 3 | 7.5190 | 0.1774 |
| 5 | 7.0908 | 0.1944 |
| 7 | 6.8963 | 0.2092 |
| 9 | 6.8224 | 0.2247 |
| 11 | 6.8045 | 0.2486 |
| 13 | 6.7926 | 0.2311 |
| 15 | **6.7863** | 0.2379 |
| 17 | 6.8016 | 0.2505 |
| 19 | 6.8102 | 0.2458 |
| 21 | 6.8268 | 0.2437 |
| 23 | 6.8395 | 0.2510 |
| 25 | 6.8584 | 0.2535 |
| 27 | 6.8839 | 0.2452 |
| 29 | 6.8975 | 0.2433 |
| 31 | 6.9131 | 0.2367 |

**Chosen k = 15** (lowest mean CV RMSE). The curve is flat between k=11 and k=17 (differences below 0.02 min), so k=15 is a sensible minimum rather than a sharp optimum — a nearby k would perform essentially the same. KNN is clearly worse than the linear model here (6.79 vs 4.78 min), which is expected for a near-linear data-generating process: local averaging adds variance without adding useful structure. All 16 CV sweeps took 5.4 seconds.

## 5. Three largest linear coefficients

Descriptive fit on the full training split. Numeric features are standardised, so a numeric coefficient is minutes per **one standard deviation**; a dummy coefficient is the difference from the **dropped baseline category**, not an absolute effect.

| rank | \|coefficient\| | coefficient | meaning |
|---|---|---|---|
| 1 | 14.0901 | +14.0901 | `weather=heavy_rain` versus dropped baseline `weather=clear` → +14.09 min |
| 2 | 11.1054 | +11.1054 | `distance_km` per 1 SD → +11.11 min |
| 3 | 5.8006 | +5.8006 | `weather=rain` versus `weather=clear` → +5.80 min |

The dropped baseline categories are printed by the script for every categorical column (`city=Bengaluru`, `weather=clear`, `payment_mode=card`, `cuisine=Biryani`, `distance_band=long`, subject to the fitted category order). These coefficients match the generator's structure — 14 min for heavy rain, 6 min for rain, 4.2 min per km — and the distance coefficient is larger only because it is expressed per standard deviation (~2.6 km), not per km.

---

## 6. Regularisation (Ridge, Lasso, ElasticNet)

Protocol is unchanged: 5-fold `KFold(shuffle=True, random_state=42)` on the training split, `neg_root_mean_squared_error`. Numeric features are standardised inside the pipeline, so the penalty applies to comparable coefficient scales. ElasticNet uses a fixed `l1_ratio = 0.5` and only its penalty strength is tuned, as the brief requires. Each row scanned by CV is also logged in `experiments/experiment_log.csv`.

| Ridge alpha | CV RMSE mean | CV RMSE std |
|---|---|---|
| 0.01 | 4.7841 | 0.1418 |
| 0.1 | 4.7841 | 0.1418 |
| **1.0** | **4.7840** | **0.1422** |
| 10 | 4.7854 | 0.1459 |
| 100 | 4.8615 | 0.1687 |
| 1000 | 5.3769 | 0.1875 |

| Lasso alpha | CV RMSE mean | CV RMSE std |
|---|---|---|
| 0.001 | 4.7835 | 0.1421 |
| 0.0032 | 4.7827 | 0.1426 |
| **0.01** | **4.7824** | **0.1446** |
| 0.0316 | 4.7868 | 0.1504 |
| 0.1 | 4.8440 | 0.1666 |
| 0.316 | 5.2778 | 0.2046 |
| 1.0 | 5.8742 | 0.1695 |
| 3.162 | 8.5370 | 0.1756 |
| 10 | 13.5031 | 0.3130 |

| ElasticNet alpha (l1_ratio 0.5) | CV RMSE mean | CV RMSE std |
|---|---|---|
| **0.001** | **4.7840** | **0.1435** |
| 0.0032 | 4.7858 | 0.1471 |
| 0.01 | 4.8033 | 0.1567 |
| 0.0316 | 4.8930 | 0.1748 |
| 0.1 | 5.1298 | 0.1900 |
| 0.316 | 5.6102 | 0.1882 |
| 1.0 | 7.0363 | 0.1895 |
| 3.162 | 10.3701 | 0.2254 |
| 10 | 13.7143 | 0.2786 |

Chosen strengths: Ridge alpha = **1** (CV 4.784030), Lasso alpha = **0.01** (CV 4.782431), ElasticNet alpha = **0.001** with l1_ratio 0.5 (CV 4.783973). On the left of each grid the penalty is too weak to change the fit; on the right it starts to bias coefficients toward zero and CV RMSE climbs steeply, so the chosen points sit at the edge of the flat region rather than at a sharp minimum.

At the chosen Lasso penalty, **8 of 33 design-matrix coefficients are exactly zero**:

`items`, `price_tier`, `hour_sin`, `hour_cos`, `city_Mumbai`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`.

These zeros have a specific meaning, not a generic one: a zeroed dummy means "this level is not distinguishable from its dropped baseline category" (`payment_mode_cod` and `payment_mode_wallet` versus `card`, `city_Mumbai` versus `Bengaluru`, `cuisine_Pizza` versus `Biryani`). `items` is largely redundant once `order_value_inr` is present, `price_tier` once `avg_prep_min` and the cuisine are present, and the two cyclical hour terms once the linear `hour` and the 19–21 `is_peak_hour` flag are present. **Lasso can set coefficients exactly to zero because its L1 penalty adds a constant-size pull toward the origin; once the data's gradient for a feature is smaller than that penalty, the optimum is exactly 0. Ridge's L2 penalty pulls proportionally to the coefficient value, so the pull shrinks as the coefficient shrinks and never reaches zero — it only asymptotes.** That is why all 33 Ridge coefficients remain non-zero at every alpha.

Honest reading: the best Lasso is only 0.0016 min better than the unregularised linear model (4.782431 vs 4.784056), which is about 1% of one fold standard deviation. The three linear variants are statistically indistinguishable; regularisation buys a smaller, sparser model, not measurable accuracy. That is expected because the generator is close to linear and the design matrix is full rank, so there is little variance for a penalty to remove.

## 7. Tree ensembles

One validation split is defined once in `src/features.py::eta_validation_split`: 80/20 of the training split, `random_state=42`, giving **7,654 rows to fit and 1,914 rows to validate**. Every `val_rmse` in the experiment log, the random-forest OOB comparison and the XGBoost early-stopping fit use exactly these rows. The test split is not part of it.

### Random forest (OOB scoring)

`RandomForestRegressor(n_estimators=300, max_depth=None, min_samples_leaf=2, max_features=1.0, oob_score=True, random_state=42)`, fitted on the 7,654-row fit part:

| figure | value |
|---|---|
| OOB R² (estimated on the 80% part) | 0.869590 |
| R² on the 20% validation part | 0.864629 |
| R² on test (reporting figure only) | 0.868037 |
| test RMSE (reporting figure only) | 5.357837 min |
| 5-fold CV RMSE on the full training split | 5.274361 ± 0.1452 |
| val RMSE on the 20% part | 5.264290 |

OOB and validation R² differ by only 0.005, so the forest is not badly over-fitted; the two estimates are close. The forest is still clearly worse than the linear family (test R² 0.868 vs 0.889 for the chosen model), which fits the near-linear generator: a piecewise-constant tree approximates a plane with many small steps and pays for it.

### Feature importance: two rankings

| rank | top-5 impurity importance (MDI) | value | top-5 permutation importance (val R² drop) | value ± std |
|---|---|---|---|---|
| 1 | `distance_km` | 0.635720 | `distance_km` | 1.103340 ± 0.038942 |
| 2 | `prep_time_min` | 0.147637 | `prep_time_min` | 0.223809 ± 0.006659 |
| 3 | `weather_clear` | 0.053064 | `weather_clear` | 0.111677 ± 0.004923 |
| 4 | `rider_load` | 0.028164 | `rider_load` | 0.040504 ± 0.003330 |
| 5 | `is_peak_hour` | 0.021631 | `is_peak_hour` | 0.037696 ± 0.000653 |

The two rankings agree on order here, but their magnitudes are not comparable: MDI distributes impurity reduction across every split, is computed on training data and is biased toward continuous features with many possible cut points, while permutation importance measures the actual R² loss when a column is shuffled on held-out rows. They can disagree — and often do in noisier data — because a feature used very often for tiny impurity gains can rank high on MDI while barely mattering on validation, and vice versa.

### XGBoost with early stopping

`XGBRegressor(n_estimators=3000, learning_rate=0.05, max_depth=6, subsample=0.9, colsample_bytree=0.9, min_child_weight=1, reg_lambda=1.0, early_stopping_rounds=50)`, fitted on the same 7,654 rows with the 1,914 validation rows as `eval_set`:

| figure | value |
|---|---|
| best iteration | **137** (138 trees used) |
| validation RMSE at the best iteration | 4.992651 min |
| 5-fold CV RMSE of a clone capped at 138 trees | 5.004374 ± 0.1363 |

`early_stopping_rounds` appears only in this validation-split fit. The CV row is a separate clone with `n_estimators = best_iteration + 1` and no early stopping, because XGBoost refuses to run early stopping inside a CV fold that carries no `eval_set` — and that restriction is exactly what the brief requires.

## 8. Validation protocol, tuning and the experiment log

The protocol, fixed before any tuning:

1. **Cross-validation** — 5-fold `KFold(n_splits=5, shuffle=True, random_state=42)` on the whole training split. Every `cv_rmse_mean`/`cv_rmse_std` comes from these same folds; no test row is involved.
2. **Validation** — the single 80/20 split above. Every `val_rmse`, the RF OOB comparison and XGBoost early stopping use it; it is never re-drawn.
3. **Test** — evaluated once, after all choices, on the chosen model refit to the full training split. Only the FINAL row of the log carries test metrics.

### Exhaustive grid search — random forest

`GridSearchCV` over 18 configurations x 5 folds (about six minutes of wall clock): `max_depth ∈ {10, 16, None}`, `min_samples_leaf ∈ {1, 2, 4}`, `max_features ∈ {0.5, 1.0}`, with `n_estimators=150`. Winner: `max_depth=None, max_features=0.5, min_samples_leaf=2`, CV RMSE **5.254431 ± 0.150055**, val RMSE 5.196436.

### Randomised search — XGBoost

`RandomizedSearchCV` over **20 sampled configurations** x 5 folds (about a minute of wall clock). Search space: `max_depth ∈ {3,4,5,6,8}`, `learning_rate ~ loguniform(0.02, 0.2)`, `subsample ~ U(0.7, 1.0)`, `colsample_bytree ~ U(0.6, 1.0)`, `min_child_weight ∈ {1,3,5,10}`, `reg_lambda ∈ {0,1,5}`, `n_estimators ∈ {200, 400}`. Winner: `colsample_bytree=0.9333`, `learning_rate=0.02981`, `max_depth=3`, `min_child_weight=10`, `n_estimators=400`, `reg_lambda=1.0`, `subsample=0.8275`; CV RMSE **4.902482 ± 0.142902**, val RMSE 4.896436.

### Experiment log

`experiments/experiment_log.csv` has **31 rows** and the required columns `run_id, model, data_version, params_json, cv_rmse_mean, cv_rmse_std, val_rmse, test_rmse, test_mae, test_r2, notes`. `data_version` is the SHA-256 of `data/train.csv`, `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`, identical in every row. Exactly **one** row (the FINAL row) contains test metrics; all other rows leave `test_*` empty. The log contains every regularisation alpha scanned (24 rows), the untuned linear and KNN models, the RF and XGBoost validation fits and both search winners.

Best configuration per family by mean CV RMSE:

| family | best configuration | CV RMSE mean | fold std | val RMSE |
|---|---|---|---|---|
| **Lasso** | **alpha = 0.01** | **4.782431** | **0.144591** | **4.770532** |
| ElasticNet | alpha = 0.001, l1_ratio 0.5 | 4.783973 | 0.1435 | 4.775193 |
| Ridge | alpha = 1 | 4.784030 | 0.1422 | 4.776156 |
| LinearRegression | no penalty | 4.784056 | 0.141785 | 4.776465 |
| XGBoost (random search) | depth 3, lr 0.0298 | 4.902482 | 0.142902 | 4.896436 |
| XGBoost (early stopping) | 138 trees, depth 6 | 5.004374 | 0.1363 | 4.992651 |
| Random forest (grid) | depth None, max_features 0.5 | 5.254431 | 0.150055 | 5.196436 |
| Random forest (untuned) | 300 trees, leaf 2 | 5.274361 | 0.1452 | 5.264290 |
| KNN | k = 15 | 6.786277 | 0.2379 | 6.675923 |

**Chosen model: Lasso with alpha = 0.01**, by the stated rule (lowest mean CV RMSE on the training split). The margin over the next four models is under 0.002 min against a fold standard deviation of about 0.14 min — a near-tie that the rule breaks deterministically. The two tree families are 0.12–0.49 min worse and are not selected. Because the top four linear variants are effectively tied, the test number would barely move if any of them were chosen instead.

Single test evaluation of the chosen model, refit on the full 9,568-row training split:

| metric | value | versus baseline |
|---|---|---|
| test RMSE | **4.910342 min** | 14.749624 → **66.7% lower** (target ≥ 30% met) |
| test MAE | 3.537458 min | — |
| test R² | 0.889160 | — |

## 9. Residual and segment analysis

Residual is actual minus predicted on the test split, using the one chosen model (Lasso, alpha 0.01):

| figure | value |
|---|---|
| mean residual | -0.040815 min |
| residual standard deviation | 4.911200 min |
| MAE | 3.537458 min |
| median absolute residual | 2.8269 min |
| 90th percentile absolute residual | 7.2433 min |
| 95th percentile absolute residual | 9.0887 min |
| test rows | 2,392 |

A mean residual of -0.04 min means no systematic bias: the model is not consistently early or late. The spread is what matters.

| city | n | RMSE (min) | residual std (min) |
|---|---|---|---|
| Bengaluru | 518 | 4.6810 | 4.6854 |
| Delhi | 450 | 4.6666 | 4.6698 |
| Hyderabad | 426 | 4.9193 | 4.9250 |
| Mumbai | 525 | 4.8104 | 4.8148 |
| Pune | 473 | 5.4534 | 5.4454 |

Pune is the weakest city. Two effects stack there: it has the highest share of rows with missing distance (26 of 473, 5.5%) and those rows are predicted badly, and even after excluding them Pune still has the highest RMSE (4.4103 versus 4.0022–4.3561 elsewhere). This is a segment effect, not a data bug; the model has no city-specific error it can correct because the generator treats cities similarly apart from their distance mix.

| distance band | n | RMSE (min) | residual std (min) |
|---|---|---|---|
| short (≤ 3 km) | 950 | 3.5897 | 3.5916 |
| medium (3–7 km) | 1,021 | 4.1913 | 4.1922 |
| long (> 7 km) | 330 | 5.5730 | 5.5776 |
| distance missing | 91 | 13.7670 | 13.8314 |

Error spread clearly **grows with distance**: RMSE rises monotonically 3.59 → 4.19 → 5.57 min from short to long trips, and the residual standard deviation rises in step. The interpretation is direct: the model multiplies distance by a coefficient, so any error in the distance input, plus the larger natural variance of long trips, is amplified on long orders. An ETA should therefore be presented as a range that widens with distance, not as a precise minute count. The **distance-missing segment is unusable for point estimates** (RMSE 13.77 min, essentially the 14.75 min mean baseline): 91 test orders have no distance, and for those the service should say the estimate is unavailable or fall back to a much wider promise rather than quote 54 minutes.

In business language: a typical ETA is off by about **3.5 minutes**, and 90% of orders are within about **7.2 minutes**. Two limitations: the model is trained on synthetic data from a near-linear generator, so these error levels are optimistic for real traffic; and the two segments where it should not be trusted — long trips and orders with missing distance — are exactly the ones where a wrong promise is most expensive.

## 10. Saved artefact

| item | value |
|---|---|
| path | `models/eta_pipeline.joblib` |
| size | **3,537 bytes** (0.0034 MB; limit 25 MB) |
| SHA-256 | `29eb982a7a4e6ed8fb24a9e7fe16a4386531fbf1b857dfee63f7c881d1403ed4` |
| structure | `FunctionTransformer(build_features, kw_args={"freq_counts": ...})` → imputer/scaler/one-hot (`drop="first"`) → `Lasso(alpha=0.01)` |
| reload check | predictions on five test rows match the in-memory pipeline within 0.00e+00 min |
| five-row predictions (min) | 49.4989, 57.0948, 58.7820, 35.3078, 58.5045 |

The artefact is small because the chosen model is linear (33 coefficients); the 25 MB limit is not a concern for this family, but it will matter for the cancellation model and the neural challenger later. The frequency-count dictionary, imputer statistics, scaler and one-hot categories all travel inside the pickle, so serving needs only this one file and `data/restaurants.csv`.

**Security note:** joblib uses pickle, and unpickling executes arbitrary code. Model files must only ever be loaded from a trusted source — never from a download, a user upload, or an untrusted network path.

