# Part A — Data Foundation and Statistical Audit

All figures below are printed by a single script:

```
set PYTHONPATH=.
python scripts/partA_clean_and_audit.py
```

The script is deterministic (seed 42). It writes `data/train.csv`, `data/test.csv`,
`data/train_imputed.csv` and `data/test_imputed.csv`, and prints every number quoted here.
The raw data itself comes from `data/generate_data.py` (seed 2026), committed unchanged.

---

## 1. What the raw file looks like

`data/orders.csv` is loaded with the exact call the brief requires:

```python
pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
```

`keep_default_na=False` matters: pandas would otherwise convert the literal text `NA` in
`weather` into a missing value on load, and cleaning step 2 would then have nothing to fix.
With this call, genuinely empty cells still load as missing and the string `NA` stays a string
until step 2 — which is exactly the count change the audit expects.

Raw file: **12,400 rows, 16 columns**, containing 400 exact duplicates, two timestamp formats,
four city-spelling variants, 1,254 basket values stored as text (`INR 1,240`), literal `NA`
weather values, 25 orders with `items == 0` and 15 orders with `distance_km == -1.0`.

---

## 2. Cleaning log

`src/cleaning.py::clean_orders` applies the four steps in the required order. After every stage
the script records the row count and the total number of missing cells across
`distance_km`, `prep_time_min`, `rider_load` and `weather`.

| step | rows | missing cells |
|---|---|---|
| 0. raw file as loaded | 12,400 | 1,245 |
| 1. drop exact duplicate rows (−400 rows) | 12,000 | 1,200 |
| 2. standardise strings; text `NA` in weather → missing | 12,000 | 1,440 |
| 3. parse `order_value_inr` text and `order_ts` (two formats) | 12,000 | 1,440 |
| 4. drop impossible values (−25 `items == 0`, −15 `distance_km < 0`) | **11,960** | 1,437 |

Per-column breakdown of the same stages:

| step | distance_km | prep_time_min | rider_load | weather |
|---|---|---|---|---|
| 0. raw | 493 | 376 | 376 | 0 |
| 1. after dedup | 480 | 360 | 360 | 0 |
| 2. after string standardisation | 480 | 360 | 360 | 240 |
| 3. after type correction | 480 | 360 | 360 | 240 |
| 4. after impossible-value removal | 479 | 360 | 359 | 239 |

Each stage changes the counts exactly where it acts, and nowhere else:

* step 1 removes 400 duplicate rows and therefore 45 missing cells (`1,245 → 1,200`);
* step 2 converts 240 text `NA` weather values into true missing values (`1,200 → 1,440`);
* step 3 changes no row and no missing cell — it only converts types, which is the
  proof that both timestamp formats were parsed, not dropped;
* step 4 removes 40 rows and 3 missing cells (`1,440 → 1,437`).

### The two timestamp formats

`order_ts` mixes `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`. The two formats are parsed
separately, each with its own explicit `format` string, because every "mixed" alternative is
silently wrong on this file:

* `pd.to_datetime(..., format="mixed")` reads day-first dates with day ≤ 12 as month-first
  (e.g. `05/03/2026` becomes 5 March instead of 3 May);
* `format="mixed", dayfirst=True` instead corrupts the year-first dates whose day ≤ 12;
* a plain call without `format` raises `ValueError` on pandas 3.x.

Parsing format A first and format B on the leftovers (with `errors="coerce"` and an immediate
assertion that nothing is left unparsed) is unambiguous. The cleaned range is
**2026-01-01 11:03 to 2026-04-30 23:04**, fully inside the expected window.

### Assertions enforced

Plain `assert` statements, so a failure is loud:

| assertion | result |
|---|---|
| no duplicate rows remain | 0 duplicates |
| city has exactly the five expected values | Bengaluru, Delhi, Hyderabad, Mumbai, Pune |
| `items >= 1` | min 1, max 39 |
| `distance_km > 0` wherever present | min 0.40 over 11,481 present values |
| every `order_ts` parsed and inside 2026-01-01 00:00 … 2026-04-30 23:59 | passes |
| `order_value_inr` numeric and complete | float64, 0 missing |

**Cleaned row count: 11,960.**

`order_value_inr` and `items` are deliberately *not* clipped: the 120 injected abnormal baskets
(25–39 items, INR 14,000–40,000) must survive intact because Part C scores anomaly detectors
against them. Only truly impossible values (`items == 0`, negative distance) are removed.

---

## 3. Split, outlier flags and imputation

The split happens **before** any statistic is computed, so nothing downstream can leak test
information.

| item | value |
|---|---|
| split | 80/20 stratified on `cancelled`, `random_state=42` |
| train rows | 9,568 |
| test rows | 2,392 |
| cancelled rate, train | 0.0654 |
| cancelled rate, test | 0.0656 |

`data/train.csv` and `data/test.csv` keep their missing values; Part B's pipelines impute inside
cross-validation.

### (a) Outlier flag

IQR fences on `order_value_inr`, computed on the training set only and then applied unchanged
to both splits:

| statistic | value |
|---|---|
| Q1 | 404.00 |
| Q3 | 1,066.00 |
| IQR | 662.00 |
| lower fence | −589.00 |
| upper fence | 2,059.00 |
| `is_value_outlier == 1`, train | 124 |
| `is_value_outlier == 1`, test | 30 |

Flagged rows are **kept**; the flag is a feature/analysis column, not a filter. The lower fence
is negative because the basket distribution is strongly right-skewed (skew 10.58 in section 6),
so the IQR rule can only ever flag high baskets — a limitation worth stating rather than hiding.

### (b) Imputation

Medians for `distance_km`, `prep_time_min`, `rider_load` and the mode for `weather`, all
computed on train and applied to both splits:

| statistic | train value |
|---|---|
| median `distance_km` | 3.56 |
| median `prep_time_min` | 18.20 |
| median `rider_load` | 2.00 |
| mode `weather` | clear |

Missing cells after imputation: **train 1,148 → 0**, **test 289 → 0** (asserted in code).
This is why `train_imputed.csv` / `test_imputed.csv` exist separately from the raw splits.
The test split was never used to compute a median, a mode, a fence, a skewness or a test
statistic.

---

## 4. Merges with restaurants and customers

The imputed training frame is left-joined twice. Two differently named indicators are used
because pandas raises `ValueError` when the second merge reuses the default `_merge` name, and
`customers.city` is dropped before the merge so that the order-level `city` column is not
silently renamed or duplicated.

| merge | indicator | `both` | `left_only` | `right_only` |
|---|---|---|---|---|
| restaurants on `restaurant_id` | `_merge_restaurant` | 9,568 | 0 | 0 |
| customers on `customer_id` | `_merge_customer` | 9,568 | 0 | 0 |

Result: **9,568 rows × 27 columns**. Both "no unmatched row" assertions pass, so every order
has a known restaurant and customer.

### (a) Mean delivery time, order count and cancellation rate by city × weather (train)

| city | weather | orders | mean delivery time (min) | cancellation rate |
|---|---|---|---|---|
| Bengaluru | clear | 1,332 | 51.6830 | 0.0593 |
| Bengaluru | heavy_rain | 140 | 65.6164 | 0.1643 |
| Bengaluru | rain | 420 | 57.9879 | 0.0524 |
| Delhi | clear | 1,304 | 51.3877 | 0.0521 |
| Delhi | heavy_rain | 149 | 64.7141 | 0.1342 |
| Delhi | rain | 409 | 57.2132 | 0.0465 |
| Hyderabad | clear | 1,249 | 51.4180 | 0.0568 |
| Hyderabad | heavy_rain | 119 | 65.8387 | 0.1176 |
| Hyderabad | rain | 365 | 56.6504 | 0.0630 |
| Mumbai | clear | 1,502 | 51.4955 | 0.0732 |
| Mumbai | heavy_rain | 186 | 64.6113 | 0.1344 |
| Mumbai | rain | 431 | 58.1499 | 0.0742 |
| Pune | clear | 1,372 | 51.6214 | 0.0510 |
| Pune | heavy_rain | 162 | 67.6938 | 0.1605 |
| Pune | rain | 428 | 57.2152 | 0.0561 |

Weather dominates: every city moves from ~51–52 minutes clear to ~57–58 rain to ~65–68
heavy rain, and cancellation rate roughly triples in heavy rain (≈0.12–0.16 versus ≈0.05–0.07
clear). City differences inside a weather band are small.

### (b) Share of train orders slower than 60 minutes, by city

| city | % of orders with `delivery_time_min > 60` |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

The spread across cities is under 1.6 percentage points — the first hint that city is a weak
driver of ETA compared with distance and weather, later confirmed by test (ii).

---

## 5. NumPy cross-check (no row loops)

`delivery_time_min`, `city` and `weather` are converted to NumPy arrays and both tables are
recomputed with Boolean masks, `np.bincount`/`np.add.at` and axis operations — no Python loop
over rows. City and weather codes come from `pd.Categorical(..., categories=...)` so the
column order is fixed instead of alphabetical.

| comparison | max absolute difference |
|---|---|
| per-city share of orders > 60 min (NumPy vs pandas) | 0.000e+00 |
| 5×3 matrix of mean delivery time by city × weather (NumPy vs pandas) | 1.066e-13 |

Both are far inside the required 1e-6 agreement, so the vectorised path is numerically
identical to the `groupby` path. The 5×3 matrix (rows Bengaluru, Delhi, Hyderabad, Mumbai,
Pune; columns clear, rain, heavy_rain):

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

---

## 6. Exploratory analysis (training set only)

### Skewness before and after a log1p transform

| feature | skewness (raw) | skewness (log1p) | min | max |
|---|---|---|---|---|
| `delivery_time_min` | 0.7173 | −0.0730 | 19.20 | 127.10 |
| `order_value_inr` | 10.5778 | 0.6741 | 60.00 | 39,937.00 |

The ETA target is only mildly right-skewed and a log transform slightly over-corrects it
(0.72 → −0.07), so I keep it untransformed and optimise RMSE on minutes — an interpretable loss.
The basket value is extremely skewed (10.58): a log transform removes almost all of it
(0.67). That is why section 3's IQR lower fence is negative and why Part C needs robust
anomaly rules rather than a z-score on raw value alone.

### Correlations with the ETA target (train, Pearson)

| feature | Pearson r |
|---|---|
| `distance_km` | 0.7820 |
| `prep_time_min` | 0.3703 |
| `avg_prep_min` (restaurant average, from the merge) | 0.3310 |

Below the top three: `rider_load` 0.1915, `order_value_inr` 0.0210, `items` 0.0148,
`promo_used` −0.0100. Distance is by far the strongest single signal; restaurant prep time adds
a second, partly independent signal (individual `prep_time_min` beats the restaurant average,
so the per-order value carries information the average does not).

### Data-quality assessment

| dimension | concrete defect | affected rows / cells | cleaning step that fixed it |
|---|---|---|---|
| Accuracy | `order_value_inr` stored as text with unit and thousands separator (`INR 1,240`) | 1,254 raw rows | step 3 — strip `INR`/`,` and cast to float |
| Accuracy | impossible values: `items == 0` and `distance_km == -1.0` | 25 + 15 raw rows (40 removed) | step 4 — drop rows |
| Completeness | missing `distance_km`, `prep_time_min`, `rider_load` | 1,245 missing cells over 1,210 raw rows (1,437 cells over 1,379 cleaned rows) | imputation with train-only medians |
| Completeness | text `NA` in `weather` hiding as a category | 246 raw rows (240 after dedup) | step 2 — convert to missing, then impute with train mode |
| Consistency | four city spellings/casings plus padded whitespace (`Bangalore`, `BENGALURU`, `" Mumbai "`) | 1,481 raw rows differ from the canonical form | step 2 — strip, title-case, map Bangalore → Bengaluru |
| Consistency | two date formats in one column | 2,484 raw rows use `DD/MM/YYYY HH:MM` | step 3 — parse both formats explicitly |
| Consistency | 400 exact duplicate rows | 400 raw rows | step 1 — keep first occurrence |
| Timeliness | none found: every timestamp lies inside 2026-01-01 … 2026-04-30 and the file is generated per run, so no staleness or clock-skew defect exists to fix | 0 rows | not applicable |

The honest entry is timeliness: there is no defect, and "none found, 0 rows" is a valid answer.
I did not invent a fix for a problem the data does not have.

---

## 7. Hypothesis tests (imputed training set, α = 0.05)

### (i) Does rain change delivery time?

* **H0:** mean `delivery_time_min` is the same for `clear` and `rain` orders.
* **H1:** the means differ (two-sided).

Shapiro-Wilk on random samples of 500 rows per group (seed 42):

| group | population size | W | p-value |
|---|---|---|---|
| clear | 6,759 | 0.961879 | 4.31e−10 |
| rain | 2,053 | 0.976336 | 3.07e−07 |

Both p-values are far below 0.05, so normality is rejected for both groups and the parametric
t-test is not appropriate; the rank-based **Mann-Whitney U** test is used instead. It does not
assume normality and is robust to the right tail caused by long-distance heavy-rain orders.

| statistic | value |
|---|---|
| test | Mann-Whitney U (two-sided) |
| U | 91,352.0 |
| p-value | 1.73e−13 |
| sample mean, clear | 50.9910 min |
| sample mean, rain | 57.2946 min |

**Decision:** reject H0. Rain is associated with roughly 6 extra minutes of delivery time.
*Business decision:* keep a weather buffer in the promised ETA and pre-emptively re-assign
riders when rain starts, because the slowdown is real and large relative to typical noise.

### (ii) Does the city change delivery time?

* **H0:** mean `delivery_time_min` is equal across Bengaluru, Delhi, Hyderabad, Mumbai, Pune.
* **H1:** at least one city differs.

Per-city Shapiro-Wilk on 500-row samples rejects normality for all five cities
(W between 0.956 and 0.980, all p < 3e−6), and Levene's test does not reject equal spread
(statistic 0.3818, p = 0.8218). Because the normality assumption behind one-way ANOVA fails,
the non-parametric **Kruskal-Wallis H** test is used.

| statistic | value |
|---|---|
| test | Kruskal-Wallis H |
| H | 2.9936 |
| p-value | 0.5589 |
| city means | Bengaluru 54.11, Delhi 53.73, Hyderabad 53.51, Mumbai 54.00, Pune 54.17 |
| city medians | 52.4, 52.0, 51.5, 51.9, 52.5 |

**Decision:** fail to reject H0 (p = 0.56). *Business meaning:* city is not a meaningful driver
of delivery time in this data — a single city-agnostic ETA model is justified and five
city-specific models would add complexity for no measurable gain. The apparent city differences
in section 4(a) are explained by weather mix, not by city.

### (iii) Is payment mode independent of cancellation?

* **H0:** `payment_mode` and `cancelled` are independent.
* **H1:** they are associated.

Observed counts:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1,810.2690 | 126.7310 |
| cod | 1,701.8585 | 119.1415 |
| upi | 4,577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

| statistic | value |
|---|---|
| test | chi-square test of independence |
| χ² | 182.2249 |
| degrees of freedom | 3 |
| p-value | 2.92e−39 |
| cancellation rate by mode | cod 0.1356, upi 0.0500, card 0.0496, wallet 0.0417 |

**Decision:** reject H0. Cash-on-delivery orders cancel at roughly 2.7× the rate of prepaid
orders. *Business decision:* treat COD as a risk factor in the cancellation model and target
confirmation calls there — but note that **association is not causation**: COD may simply proxy
for higher basket values, less-committed customers or impulse ordering, so blocking COD would
not necessarily cut cancellations by the size of this gap.

### (iv) 95% confidence interval of the mean delivery time

| statistic | value |
|---|---|
| n | 9,568 |
| mean x̄ | 53.9166 min |
| standard deviation s | 14.5575 min |
| standard error s/√n | 0.148825 |
| 95% CI (x̄ ± 1.96·s/√n) | **[53.6249, 54.2083] min** |

**Correct interpretation:** if this sampling procedure were repeated many times, about 95% of the
intervals built this way would contain the true mean delivery time. It is *not* correct to say
there is a 95% probability that the true mean lies in this particular interval — the parameter is
fixed, the interval is what varies.

The interval is narrow (±0.29 min) because n is large; the practical spread of individual orders
(s = 14.56 min, maximum 127.1 min) is roughly 50× wider than the uncertainty in the mean. That gap
is the reason ETA is presented as an estimate with a range, not a promise.

### Error types for test (i)

* **Type I error:** concluding that rain changes delivery time when in truth it does not —
  rejecting a true H0. Here that would mean building a weather buffer into the promised ETA for
  no reason, inflating estimates and mis-setting customer expectations; its probability is capped
  at α = 0.05.
* **Type II error:** failing to detect a real rain effect because the sample was too small or too
  noisy — not rejecting a false H0. Here that would mean quoting clear-weather ETAs during rain
  and systematically over-promising, which is the costlier operational mistake; β falls as n grows
  and is not directly controlled by α.

---

## 8. What this part does not do

* No feature engineering, no model fitting and no threshold choice — that is Part B. `train.csv`
  is intentionally left with missing values so Part B's pipelines impute inside CV.
* The test split was written and then left untouched: no fence, median, mode, skewness or test
  statistic in this report is computed from it.
* The 120 injected abnormal baskets are deliberately preserved; Part C scores detectors against
  `data/anomaly_truth.csv`.

## 9. Files produced

| file | rows | purpose |
|---|---|---|
| `data/train.csv` | 9,568 | training split, missing values preserved, `is_value_outlier` added |
| `data/test.csv` | 2,392 | test split, same schema, never used for statistics |
| `data/train_imputed.csv` | 9,568 | training split with train-only medians/mode applied |
| `data/test_imputed.csv` | 2,392 | test split imputed with the same train statistics |
