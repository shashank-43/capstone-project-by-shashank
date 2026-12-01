"""Part A: data foundation and statistical audit.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partA_clean_and_audit.py

The script prints every number quoted in ``reports/partA_data_audit.md``.
Nothing learned here is ever derived from the test split: the split happens first,
and every fence, median, mode, skewness and test statistic afterwards uses the
training part only (or is explicitly labelled as a training-only statistic).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    EXPECTED_CITIES,
    MISSING_CHECK_COLS,
    assert_clean_orders,
    clean_orders,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
)

SEED = 42
DATA = Path("data")
TEST_SIZE = 0.2
WEATHERS = ["clear", "rain", "heavy_rain"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def md(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            if isinstance(value, (float, np.floating)):
                cells.append(floatfmt.format(float(value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------- #
# 1-2. load, clean, assert
# --------------------------------------------------------------------------- #
heading("1. LOAD AND CLEAN")
raw = load_raw_orders(DATA / "orders.csv")
print(f"raw rows: {len(raw)}  raw columns: {raw.shape[1]}")

clean, log = clean_orders(raw)
assert_clean_orders(clean)

print("\nCleaning log (rows and missing cells after each stage):")
print(md(log.drop(columns=["missing_by_column"])))

print("\nMissing cells per audited column per stage:")
print(
    md(
        pd.DataFrame(
            [{"step": r["step"], **r["missing_by_column"]} for _, r in log.iterrows()]
        )
    )
)

print(f"\nCLEANED ROW COUNT: {len(clean)}")
print(f"duplicate rows: {int(clean.duplicated().sum())}")
print(f"cities: {sorted(clean['city'].unique().tolist())}")
print(f"items min: {int(clean['items'].min())}  items max: {int(clean['items'].max())}")
print(
    "distance_km present: "
    f"{int(clean['distance_km'].notna().sum())}  min: {clean['distance_km'].min():.2f}"
)
print(
    "order_ts range: "
    f"{clean['order_ts'].min():%Y-%m-%d %H:%M} .. {clean['order_ts'].max():%Y-%m-%d %H:%M}"
)
print(f"order_value_inr dtype: {clean['order_value_inr'].dtype}")
print(f"ALL POST-CLEAN ASSERTIONS PASSED")

# --------------------------------------------------------------------------- #
# 3. split -> outlier flags -> imputation
# --------------------------------------------------------------------------- #
heading("3. TRAIN/TEST SPLIT, OUTLIER FLAGS, IMPUTATION")
train, test = train_test_split(
    clean, test_size=TEST_SIZE, random_state=SEED, stratify=clean["cancelled"]
)
train = train.reset_index(drop=True)
test = test.reset_index(drop=True)
print(f"train rows: {len(train)}  test rows: {len(test)}  (test_size={TEST_SIZE}, seed={SEED})")
print(
    "cancelled rate -> train: "
    f"{train['cancelled'].mean():.4f}  test: {test['cancelled'].mean():.4f}"
)

train, test, fences = flag_outliers(train, test)
print("\nIQR fences on order_value_inr (computed on train only):")
print(
    f"  Q1={fences['q1']:.2f}  Q3={fences['q3']:.2f}  IQR={fences['iqr']:.2f}  "
    f"lower={fences['lower']:.2f}  upper={fences['upper']:.2f}"
)
print(f"  is_value_outlier=1 -> train: {int(train['is_value_outlier'].sum())}"
      f"  test: {int(test['is_value_outlier'].sum())}")

train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)

train_imp, test_imp, impute_stats = impute_train_test(train, test)
print("\nImputation statistics (train only):")
print(f"  medians: {impute_stats['medians']}")
print(f"  weather mode: {impute_stats['weather_mode']}")
print(f"  missing cells after imputation -> train: {int(train_imp[MISSING_CHECK_COLS].isna().sum().sum())}"
      f"  test: {int(test_imp[MISSING_CHECK_COLS].isna().sum().sum())}")

train_imp.to_csv(DATA / "train_imputed.csv", index=False)
test_imp.to_csv(DATA / "test_imputed.csv", index=False)
print("  wrote data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv")

cleaning_log_table = log.drop(columns=["missing_by_column"]).assign(
    step=lambda d: d["step"].astype(str)
)
extra = pd.DataFrame(
    [
        {
            "step": f"5. flag outliers on order_value_inr "
                    f"(train {int(train['is_value_outlier'].sum())} / "
                    f"test {int(test['is_value_outlier'].sum())} flagged, rows kept)",
            "rows": len(train),
            "missing_cells": int(train[MISSING_CHECK_COLS].isna().sum().sum()),
        },
        {
            "step": "6. impute train-only medians + mode (train)",
            "rows": len(train_imp),
            "missing_cells": int(train_imp[MISSING_CHECK_COLS].isna().sum().sum()),
        },
        {
            "step": "6b. impute with the same train statistics (test)",
            "rows": len(test_imp),
            "missing_cells": int(test_imp[MISSING_CHECK_COLS].isna().sum().sum()),
        },
    ]
)
full_log = pd.concat([cleaning_log_table, extra], ignore_index=True)
print("\nFull cleaning + split + imputation log:")
print(md(full_log))

# --------------------------------------------------------------------------- #
# 4. merges
# --------------------------------------------------------------------------- #
heading("4. MERGE WITH RESTAURANTS AND CUSTOMERS")
restaurants = pd.read_csv(DATA / "restaurants.csv")
customers = pd.read_csv(DATA / "customers.csv").drop(columns=["city"])

merged = train_imp.merge(
    restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
)
merged = merged.merge(
    customers, on="customer_id", how="left", indicator="_merge_customer"
)

assert (merged["_merge_restaurant"] == "both").all(), "unmatched restaurant rows"
assert (merged["_merge_customer"] == "both").all(), "unmatched customer rows"
print(f"merged rows: {len(merged)}  columns: {merged.shape[1]}")
print("merge indicators:", merged["_merge_restaurant"].value_counts().to_dict(),
      merged["_merge_customer"].value_counts().to_dict())

by_city_weather = (
    merged.groupby(["city", "weather"], as_index=False)
    .agg(
        orders=("order_id", "count"),
        mean_delivery_time_min=("delivery_time_min", "mean"),
        cancellation_rate=("cancelled", "mean"),
    )
    .sort_values(["city", "weather"])
)
print("\n(a) Mean delivery time, order count and cancellation rate by city x weather (train):")
print(md(by_city_weather))

city_pct = (
    (merged["delivery_time_min"] > 60).groupby(merged["city"]).mean() * 100
).sort_index()
print("\n(b) Percentage of train orders with delivery_time_min > 60, by city:")
city_pct_table = city_pct.rename("pct_over_60").reset_index()
print(md(city_pct_table, floatfmt="{:.6f}"))

# --------------------------------------------------------------------------- #
# 5. NumPy exercise
# --------------------------------------------------------------------------- #
heading("5. NUMPY CROSS-CHECK (NO ROW LOOPS)")
dt = merged["delivery_time_min"].to_numpy(dtype=float)
city_arr = merged["city"].to_numpy()
weather_arr = merged["weather"].to_numpy()

# Fixed category order so the NumPy columns line up with the pandas pivot.
city_code = pd.Categorical(city_arr, categories=EXPECTED_CITIES).codes
weather_code = pd.Categorical(weather_arr, categories=WEATHERS).codes
assert (city_code >= 0).all() and (weather_code >= 0).all()

over_60 = dt > 60
counts_by_city = np.bincount(city_code, minlength=5).astype(float)
over_by_city = np.bincount(city_code, weights=over_60.astype(float), minlength=5)
np_pct = over_by_city / counts_by_city * 100.0

counts = np.zeros((5, len(WEATHERS)))
np.add.at(counts, (city_code, weather_code), 1.0)
totals = np.zeros_like(counts)
np.add.at(totals, (city_code, weather_code), dt)
np_matrix = totals / counts

pandas_pct = city_pct.reindex(EXPECTED_CITIES).to_numpy(dtype=float)
pandas_matrix = (
    by_city_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min")
    .reindex(index=EXPECTED_CITIES, columns=WEATHERS)
    .to_numpy(dtype=float)
)

pct_diff = float(np.max(np.abs(np_pct - pandas_pct)))
matrix_diff = float(np.max(np.abs(np_matrix - pandas_matrix)))
print("NumPy per-city % delivery>60 vs pandas:")
print(md(pd.DataFrame({"city": EXPECTED_CITIES,
                       "pandas_pct": pandas_pct,
                       "numpy_pct": np_pct,
                       "abs_diff": np.abs(np_pct - pandas_pct)}), floatfmt="{:.10f}"))
print("\nNumPy 5x3 mean delivery-time matrix (rows = cities, cols = "
      f"{WEATHERS}):")
print(md(pd.DataFrame(np_matrix, index=EXPECTED_CITIES, columns=WEATHERS), floatfmt="{:.6f}"))
print(f"\nMAX ABS DIFFERENCE per-city %: {pct_diff:.3e}")
print(f"MAX ABS DIFFERENCE 5x3 matrix: {matrix_diff:.3e}")
assert pct_diff <= 1e-6 and matrix_diff <= 1e-6, "NumPy and pandas disagree"

# --------------------------------------------------------------------------- #
# 6. EDA on the training set only
# --------------------------------------------------------------------------- #
heading("6. EDA (TRAINING SET ONLY)")
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    values = train_imp[col].astype(float)
    skew_rows.append(
        {
            "feature": col,
            "skew_raw": float(values.skew()),
            "skew_log1p": float(np.log1p(values).skew()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    )
print("Skewness before/after log1p (train):")
print(md(pd.DataFrame(skew_rows)))

numeric_candidates = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
corr = (
    merged[numeric_candidates + ["delivery_time_min"]]
    .corr(numeric_only=True)["delivery_time_min"]
    .drop("delivery_time_min")
    .sort_values(key=lambda s: s.abs(), ascending=False)
)
corr_table = corr.head(3).rename("pearson_r").reset_index().rename(columns={"index": "feature"})
print("\nThree features most correlated with delivery_time_min (train, Pearson):")
print(md(corr_table))
print("\nFull correlation list for reference:")
print(md(corr.rename("pearson_r").reset_index().rename(columns={"index": "feature"})))

# --------------------------------------------------------------------------- #
# 7. hypothesis tests on the imputed training set
# --------------------------------------------------------------------------- #
heading("7. HYPOTHESIS TESTS (TRAINING SET ONLY)")
rng = np.random.default_rng(SEED)
alpha = 0.05

clear = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy(float)
rain = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy(float)
assert len(clear) >= 500 and len(rain) >= 500
clear_sample = rng.choice(clear, 500, replace=False)
rain_sample = rng.choice(rain, 500, replace=False)

w_clear, p_clear = stats.shapiro(clear_sample)
w_rain, p_rain = stats.shapiro(rain_sample)
print("(i) Shapiro-Wilk normality, n=500 per group")
print(md(pd.DataFrame([
    {"group": "clear", "n_population": len(clear), "W": w_clear, "p_value": p_clear},
    {"group": "rain", "n_population": len(rain), "W": w_rain, "p_value": p_rain},
]), floatfmt="{:.6g}"))

both_normal = p_clear > alpha and p_rain > alpha
if both_normal:
    stat_i, p_i = stats.ttest_ind(clear_sample, rain_sample, equal_var=False)
    test_i = "Welch two-sample t-test"
else:
    stat_i, p_i = stats.mannwhitneyu(clear_sample, rain_sample, alternative="two-sided")
    test_i = "Mann-Whitney U"
print(f"  -> both groups normal at alpha={alpha}: {both_normal}")
print(f"  -> test used: {test_i}")
print(f"     statistic={stat_i:.6f}  p_value={p_i:.6g}")
print(f"     mean clear (sample)={clear_sample.mean():.4f}  mean rain (sample)={rain_sample.mean():.4f}")

levene_stat, levene_p = stats.levene(
    *(train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy(float) for c in EXPECTED_CITIES)
)
shapiro_rows = []
for city in EXPECTED_CITIES:
    values = train_imp.loc[train_imp["city"] == city, "delivery_time_min"].to_numpy(float)
    w, p = stats.shapiro(rng.choice(values, 500, replace=False))
    shapiro_rows.append({"city": city, "n": len(values), "W": w, "p_value": p})
shapiro_city = pd.DataFrame(shapiro_rows)
print("\n(ii) Per-city Shapiro-Wilk (n=500 sample each) and Levene spread test")
print(md(shapiro_city, floatfmt="{:.6g}"))
print(f"     Levene statistic={levene_stat:.6f}  p_value={levene_p:.6g}")

all_city_normal = bool((shapiro_city["p_value"] > alpha).all())
groups = [train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy(float) for c in EXPECTED_CITIES]
if all_city_normal and levene_p > alpha:
    stat_ii, p_ii = stats.f_oneway(*groups)
    test_ii = "one-way ANOVA"
else:
    stat_ii, p_ii = stats.kruskal(*groups)
    test_ii = "Kruskal-Wallis H"
city_means = (
    train_imp.groupby("city")["delivery_time_min"].agg(["count", "mean", "std", "median"]).reindex(EXPECTED_CITIES)
)
print(f"  -> all five city samples normal: {all_city_normal}; equal variances: {levene_p > alpha}")
print(f"  -> test used: {test_ii}")
print(f"     statistic={stat_ii:.6f}  p_value={p_ii:.6g}")
print(md(city_means.reset_index()))

by_pay = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
chi2_stat, chi2_p, chi2_dof, expected = stats.chi2_contingency(by_pay)
print("\n(iii) Chi-square: payment_mode x cancelled")
print("Observed:")
print(md(by_pay.reset_index()))
print("Expected:")
expected_df = pd.DataFrame(expected, index=by_pay.index, columns=by_pay.columns).reset_index()
expected_df = expected_df.rename(columns={"index": "payment_mode"})
print(md(expected_df))
print(f"     chi2={chi2_stat:.6f}  dof={chi2_dof}  p_value={chi2_p:.6g}")

values = train_imp["delivery_time_min"].to_numpy(float)
n = values.size
mean = float(values.mean())
sd = float(values.std(ddof=1))
se = sd / np.sqrt(n)
ci_low, ci_high = mean - 1.96 * se, mean + 1.96 * se
print("\n(iv) 95% confidence interval of mean delivery_time_min")
print(f"     n={n}  mean={mean:.4f}  sd={sd:.4f}  se={se:.6f}")
print(f"     CI = {mean:.4f} +/- 1.96 * {se:.6f} = [{ci_low:.4f}, {ci_high:.4f}]")

print("\nDone. Every figure above is quoted in reports/partA_data_audit.md.")
