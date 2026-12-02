# Part B Stage 1 — Delivery-Time (ETA) Regression

**Status (2 Dec 2026):** sections 1–5 are complete and verified. Sections 6–9 (regularisation, tree ensembles, tuning log, residual analysis and the saved artefact) are scheduled for 3 Dec 2026; their placeholders are replaced in place as soon as the runs finish.

Every number below is printed by `scripts/partB_eta_stage1.py` (sections 1–5) and will be printed by `scripts/partB_eta_stage2.py` (sections 6–9). Both run from the repository root with `set PYTHONPATH=.` and seed 42.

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

## 6. Regularisation (3 Dec)

_Pending: Ridge / Lasso / ElasticNet CV over ≥5 log-spaced penalties; zeroed Lasso coefficients and why Lasso zeros but Ridge does not._

## 7. Tree ensembles (3 Dec)

_Pending: one 80/20 validation split (seed 42); RF OOB R² vs validation R²; XGBoost best iteration with early stopping on that split only; top-5 impurity and permutation importances._

## 8. Validation protocol and experiment log (3 Dec)

_Pending: exhaustive grid + ≥20-config randomised search; `experiments/experiment_log.csv` with ≥12 runs, `data_version` SHA-256 of `data/train.csv`, test metrics in exactly one FINAL row._

## 9. Residual and segment analysis (3 Dec)

_Pending: test residual mean/std; RMSE by city, by three distance bands and for distance-missing rows; error spread versus distance; two-sentence limitations._

## 10. Saved artefact (3 Dec)

_Pending: `models/eta_pipeline.joblib`, its SHA-256 and size (<25 MB), loadability and five-row prediction check._
