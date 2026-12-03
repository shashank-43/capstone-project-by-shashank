"""Part B, Stage 1b: regularisation, tree ensembles, tuning, experiment log,
residual analysis and the saved ETA artefact.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partB_eta_stage2.py

Protocol: every hyper-parameter is chosen on the training split only, using
5-fold CV (seed 42) and the single 80/20 ETA validation split defined in
``src/features.py::eta_validation_split``. The test split is touched exactly
once, at the end, for the one FINAL row in ``experiments/experiment_log.csv``.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (
    SEED,
    TARGET,
    build_features,
    eta_validation_split,
    make_pipeline,
    make_preprocessor,
)


def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def md(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            cells.append(
                floatfmt.format(float(value))
                if isinstance(value, (float, np.floating))
                else str(value)
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Shared setup
# --------------------------------------------------------------------------- #
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train[TARGET].astype(float)
freq_counts = train["restaurant_id"].value_counts().to_dict()
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

fit_idx, val_idx = eta_validation_split(len(train))
X_fit, y_fit = train.iloc[fit_idx], y.iloc[fit_idx]
X_val, y_val = train.iloc[val_idx], y.iloc[val_idx]

data_version = sha256_file(Path("data/train.csv"))
print(f"train {len(train)} rows | fit part {len(X_fit)} | validation part {len(X_val)}")
print(f"data_version (SHA-256 of data/train.csv): {data_version}")

runs: list[dict] = []
candidates: dict[str, object] = {}


def log_run(
    model_name: str,
    params: dict,
    pipe,
    note: str,
    cv_scores=None,
    cv_mean: float | None = None,
    cv_std: float | None = None,
    val_rmse: float | None = None,
) -> dict:
    """Record one experiment. Test metrics are deliberately never passed here."""
    if cv_scores is not None:
        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))
    if cv_mean is None or cv_std is None:
        raise ValueError("cv_mean/cv_std required when cv_scores is not supplied")
    if val_rmse is None:
        fitted = clone(pipe).fit(X_fit, y_fit)
        val_rmse = rmse(y_val, fitted.predict(X_val))
    run_id = f"R{len(runs) + 1:02d}_{model_name}"
    row = {
        "run_id": run_id,
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(params, sort_keys=True, default=str),
        "cv_rmse_mean": cv_mean,
        "cv_rmse_std": cv_std,
        "val_rmse": val_rmse,
        "test_rmse": "",
        "test_mae": "",
        "test_r2": "",
        "notes": note,
    }
    runs.append(row)
    candidates[run_id] = pipe
    print(
        f"[log] {run_id:<34} cv {cv_mean:.4f} +/- {cv_std:.4f}  "
        f"val {val_rmse:.4f}"
    )
    return row


# --------------------------------------------------------------------------- #
heading("6. REGULARISATION: RIDGE, LASSO, ELASTICNET (5-FOLD CV, SEED 42)")
started = time.perf_counter()

family_specs = [
    ("Ridge", Ridge, np.logspace(-2, 3, 6), {"l1_ratio": None}),
    ("Lasso", Lasso, np.logspace(-3, 1, 9), {"l1_ratio": None}),
    ("ElasticNet", ElasticNet, np.logspace(-3, 1, 9), {"l1_ratio": 0.5}),
]
family_best: dict[str, dict] = {}

for family, cls, alphas, extra in family_specs:
    table_rows = []
    best = None
    for alpha in alphas:
        kwargs = {"alpha": float(alpha), "max_iter": 50_000}
        if extra["l1_ratio"] is not None:
            kwargs["l1_ratio"] = extra["l1_ratio"]
        pipe = make_pipeline(cls(**kwargs), freq_counts, drop_first=True)
        scores = -cross_val_score(
            pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error"
        )
        row = log_run(
            family,
            {"alpha": float(alpha), "l1_ratio": extra["l1_ratio"]},
            pipe,
            f"{family} penalty {alpha:.4g} (log-spaced grid)",
            cv_scores=scores,
        )
        table_rows.append(
            {
                "alpha": float(alpha),
                "cv_rmse_mean": scores.mean(),
                "cv_rmse_std": scores.std(),
            }
        )
        if best is None or row["cv_rmse_mean"] < best["cv_rmse_mean"]:
            best = row
    family_best[family] = best
    print(f"\n{family} grid:")
    print(md(pd.DataFrame(table_rows)))
    print(f"chosen alpha {json.loads(best['params_json'])['alpha']:.4g} "
          f"with CV RMSE {best['cv_rmse_mean']:.4f}")

print(f"\nregularisation elapsed: {time.perf_counter() - started:.1f} s")

# Descriptive full-training fit at the chosen Lasso penalty: count exact zeros.
lasso_best = family_best["Lasso"]
lasso_alpha = json.loads(lasso_best["params_json"])["alpha"]
lasso_full = make_pipeline(
    Lasso(alpha=lasso_alpha, max_iter=50_000), freq_counts, drop_first=True
).fit(train, y)
lasso_coefs = lasso_full.named_steps["model"].coef_
lasso_names = [str(n) for n in lasso_full.named_steps["prep"].get_feature_names_out()]
zero_features = [n for n, c in zip(lasso_names, lasso_coefs) if c == 0.0]
print(f"\nLasso at chosen alpha {lasso_alpha:.4g}: "
      f"{len(zero_features)} of {len(lasso_names)} coefficients exactly zero")
print("zeroed features: " + (", ".join(zero_features) if zero_features else "(none)"))

# --------------------------------------------------------------------------- #
heading("7. TREE ENSEMBLES: ONE 80/20 VALIDATION SPLIT, SEED 42")
print(f"validation split: {len(X_fit)} fit / {len(X_val)} validation, "
      f"random_state={SEED}; same rows for every val_rmse below")

# --- Random forest with out-of-bag scoring -------------------------------- #
rf_params = {
    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 2,
    "max_features": 1.0,
    "oob_score": True,
    "n_jobs": -1,
    "random_state": SEED,
}
rf_pipe = make_pipeline(RandomForestRegressor(**rf_params), freq_counts)
rf_fitted = rf_pipe.fit(X_fit, y_fit)
oob_r2 = float(rf_fitted.named_steps["model"].oob_score_)
val_rf_pred = rf_fitted.predict(X_val)
val_r2 = float(r2_score(y_val, val_rf_pred))
test_rf_pred = rf_fitted.predict(test)
test_r2_rf = float(r2_score(test[TARGET], test_rf_pred))
test_rmse_rf = rmse(test[TARGET], test_rf_pred)
print("\nRandom forest OOB vs held-out:")
print(f"  OOB R^2 (on 80% fit part)          : {oob_r2:.6f}")
print(f"  R^2 on the 20% validation part     : {val_r2:.6f}")
print(f"  R^2 on test (reporting figure only): {test_r2_rf:.6f}")
print(f"  test RMSE (reporting figure only)  : {test_rmse_rf:.6f} min")
rf_val_rmse = rmse(y_val, val_rf_pred)
rf_cv_scores = -cross_val_score(
    make_pipeline(RandomForestRegressor(**rf_params), freq_counts),
    train,
    y,
    cv=cv,
    scoring="neg_root_mean_squared_error",
)
log_run(
    "RandomForestRegressor",
    rf_params,
    rf_pipe,
    "RF with OOB scoring; val_rmse from the same 80% fit",
    cv_scores=rf_cv_scores,
    val_rmse=rf_val_rmse,
)

rf_names = [str(n) for n in rf_fitted.named_steps["prep"].get_feature_names_out()]
rf_model = rf_fitted.named_steps["model"]
impurity = sorted(
    zip(rf_names, rf_model.feature_importances_), key=lambda t: t[1], reverse=True
)
X_val_t = rf_fitted[:-1].transform(X_val)
perm = permutation_importance(
    rf_model, X_val_t, y_val, scoring="r2", n_repeats=5, random_state=SEED, n_jobs=-1
)
permutation = sorted(
    zip(rf_names, perm.importances_mean, perm.importances_std),
    key=lambda t: t[1],
    reverse=True,
)
print("\nRF top-5 impurity importance (MDI):")
for name, value in impurity[:5]:
    print(f"  {name:<32} {value:.6f}")
print("\nRF top-5 permutation importance on the validation part (R^2 drop):")
for name, value, std in permutation[:5]:
    print(f"  {name:<32} {value:.6f} +/- {std:.6f}")

# --- XGBoost with early stopping on the same validation split ------------- #
xgb_common = {
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 1,
    "reg_lambda": 1.0,
    "objective": "reg:squarederror",
    "tree_method": "hist",
}
prep_fit = make_preprocessor(drop_first=False)
Xt_fit = prep_fit.fit_transform(build_features(X_fit, freq_counts))
Xt_val = prep_fit.transform(build_features(X_val, freq_counts))

xgb_es = XGBRegressor(
    n_estimators=3000,
    early_stopping_rounds=50,
    eval_metric="rmse",
    n_jobs=-1,
    random_state=SEED,
    **xgb_common,
)
xgb_es.fit(Xt_fit, y_fit, eval_set=[(Xt_val, y_val)], verbose=False)
best_iteration = int(xgb_es.best_iteration)
es_val_pred = xgb_es.predict(Xt_val, iteration_range=(0, best_iteration + 1))
es_val_rmse = rmse(y_val, es_val_pred)
print("\nXGBoost with early stopping (no early stopping inside any CV estimator):")
print(f"  best iteration                     : {best_iteration} "
      f"({best_iteration + 1} trees used)")
print(f"  validation RMSE                    : {es_val_rmse:.6f} min")

xgb_cv_pipe = make_pipeline(
    XGBRegressor(
        n_estimators=best_iteration + 1,
        eval_metric="rmse",
        n_jobs=-1,
        random_state=SEED,
        **xgb_common,
    ),
    freq_counts,
)
xgb_cv_scores = -cross_val_score(
    xgb_cv_pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error"
)
log_run(
    "XGBRegressor_early_stopping",
    {**xgb_common, "n_estimators": best_iteration + 1,
     "early_stopping_rounds": 50},
    xgb_cv_pipe,
    "early stopping on the single validation split; CV row uses a cap at the "
    "chosen iteration (no early_stopping_rounds inside the CV estimator)",
    cv_scores=xgb_cv_scores,
    val_rmse=es_val_rmse,
)

# --------------------------------------------------------------------------- #
heading("8. VALIDATION PROTOCOL, TUNING AND EXPERIMENT LOG")
print("protocol: 5-fold KFold(shuffle=True, random_state=42) on the training "
      "split for every CV number;")
print("          one 80/20 split (seed 42) for every val_rmse, RF OOB "
      "comparison and XGBoost early stopping;")
print("          test split evaluated once, after all choices, for the FINAL row.")

# --- Exhaustive grid search: random forest -------------------------------- #
rf_grid_started = time.perf_counter()
rf_grid_base = make_pipeline(
    RandomForestRegressor(n_estimators=150, n_jobs=1, random_state=SEED),
    freq_counts,
)
rf_grid = {
    "model__max_depth": [10, 16, None],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [0.5, 1.0],
}
grid_search = GridSearchCV(
    rf_grid_base,
    rf_grid,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    refit=True,
)
grid_search.fit(train, y)
grid_cv_mean = -float(grid_search.best_score_)
grid_cv_std = float(grid_search.cv_results_["std_test_score"][grid_search.best_index_])
print(f"\nexhaustive GridSearchCV over random forest: "
      f"{len(grid_search.cv_results_['params'])} configurations x 5 folds "
      f"({time.perf_counter() - rf_grid_started:.1f} s)")
print(f"best params: {grid_search.best_params_}")
print(f"best CV RMSE: {grid_cv_mean:.6f} +/- {grid_cv_std:.6f}")
grid_run = log_run(
    "RandomForestRegressor_grid",
    grid_search.best_params_,
    grid_search.best_estimator_,
    "exhaustive GridSearchCV winner (18 configurations)",
    cv_mean=grid_cv_mean,
    cv_std=grid_cv_std,
)

# --- Randomised search: XGBoost -------------------------------------------- #
xgb_search_started = time.perf_counter()
xgb_search_base = make_pipeline(
    XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=1,
        random_state=SEED,
    ),
    freq_counts,
)
xgb_distributions = {
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__learning_rate": loguniform(0.02, 0.2),
    "model__subsample": uniform(0.7, 0.3),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__min_child_weight": [1, 3, 5, 10],
    "model__reg_lambda": [0.0, 1.0, 5.0],
    "model__n_estimators": [200, 400],
}
random_search = RandomizedSearchCV(
    xgb_search_base,
    xgb_distributions,
    n_iter=20,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    random_state=SEED,
    n_jobs=-1,
    refit=True,
)
random_search.fit(train, y)
random_cv_mean = -float(random_search.best_score_)
random_cv_std = float(
    random_search.cv_results_["std_test_score"][random_search.best_index_]
)
print(f"\nRandomizedSearchCV over XGBoost: 20 sampled configurations x 5 folds "
      f"({time.perf_counter() - xgb_search_started:.1f} s)")
print(f"best params: {random_search.best_params_}")
print(f"best CV RMSE: {random_cv_mean:.6f} +/- {random_cv_std:.6f}")
random_run = log_run(
    "XGBRegressor_random",
    random_search.best_params_,
    random_search.best_estimator_,
    "RandomizedSearchCV winner (20 sampled configurations)",
    cv_mean=random_cv_mean,
    cv_std=random_cv_std,
)

# --- Baseline, KNN and the untuned linear model are logged for comparison -- #
log_run(
    "LinearRegression",
    {"penalty": None},
    make_pipeline(LinearRegression(), freq_counts, drop_first=True),
    "unregularised linear baseline from Stage 1a",
    cv_mean=4.784056,
    cv_std=0.141785,
)
log_run(
    "KNeighborsRegressor",
    {"n_neighbors": 15},
    make_pipeline(KNeighborsRegressor(n_neighbors=15), freq_counts),
    "KNN with the k chosen in Stage 1a (k=15)",
    cv_scores=-cross_val_score(
        make_pipeline(KNeighborsRegressor(n_neighbors=15), freq_counts),
        train,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    ),
)

# --- Choose by mean CV RMSE only (never by test) --------------------------- #
best_run = min(runs, key=lambda r: r["cv_rmse_mean"])
print("\nchoice rule: lowest mean 5-fold CV RMSE on the training split")
print(f"chosen run: {best_run['run_id']}  cv {best_run['cv_rmse_mean']:.6f} "
      f"+/- {best_run['cv_rmse_std']:.6f}  val {best_run['val_rmse']:.6f}")

final_pipe = clone(candidates[best_run["run_id"]]).fit(train, y)
test_pred = final_pipe.predict(test)
test_rmse = rmse(test[TARGET], test_pred)
test_mae = float(mean_absolute_error(test[TARGET], test_pred))
test_r2 = float(r2_score(test[TARGET], test_pred))
print(f"single test evaluation: RMSE {test_rmse:.6f} min | MAE {test_mae:.6f} "
      f"| R^2 {test_r2:.6f}")
print(f"30% improvement target <= 10.324737 min: "
      f"{'MET' if test_rmse <= 10.324737 else 'NOT MET'}")

final_row = dict(best_run)
final_row.update(
    run_id="FINAL",
    test_rmse=test_rmse,
    test_mae=test_mae,
    test_r2=test_r2,
    notes=(
        best_run["notes"]
        + "; chosen by lowest mean CV RMSE; single test evaluation, refit on "
        "the full training split"
    ),
)
runs.append(final_row)

log_columns = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]
experiment_log = pd.DataFrame(runs)[log_columns]
Path("experiments").mkdir(exist_ok=True)
experiment_log.to_csv("experiments/experiment_log.csv", index=False, float_format="%.6f")
print(f"\nexperiment log: {len(experiment_log)} rows -> "
      f"experiments/experiment_log.csv")
print(f"rows with test metrics: "
      f"{int((experiment_log['test_rmse'].astype(str) != '').sum())} (must be 1)")
print(f"distinct data_version values: {experiment_log['data_version'].nunique()}")
print("rows per model (regularisation families scanned across their full grids):")
print(experiment_log["model"].value_counts().to_string())

baseline_test_rmse = rmse(test[TARGET], np.full(len(test), float(y.mean())))
print(f"\nbaseline test RMSE recomputed from the training mean: "
      f"{baseline_test_rmse:.6f} min")
print(f"chosen-model test RMSE is "
      f"{100.0 * (1.0 - test_rmse / baseline_test_rmse):.2f}% lower than baseline")

# --------------------------------------------------------------------------- #
heading("9. RESIDUAL AND SEGMENT ANALYSIS (SINGLE TEST EVALUATION)")
test_y = test[TARGET].astype(float)
residual = test_y.to_numpy() - test_pred
abs_residual = np.abs(residual)
p50, p90, p95 = np.percentile(abs_residual, [50, 90, 95])
print(f"test residuals (actual - predicted): mean {residual.mean():.6f} min, "
      f"std {residual.std(ddof=1):.6f} min, n {len(residual)}")
print("a typical estimate is off by "
      f"{np.abs(residual).mean():.3f} min on average (MAE)")
print(f"absolute residual percentiles: p50 {p50:.4f} | p90 {p90:.4f} | "
      f"p95 {p95:.4f} min")

distance = pd.to_numeric(test["distance_km"], errors="coerce")
distance_present = distance.notna().to_numpy()

city_rows = []
for city, group in test.groupby("city", sort=True):
    mask = test["city"].to_numpy() == city
    present = mask & distance_present
    city_rows.append(
        {
            "city": city,
            "n": int(mask.sum()),
            "rmse": rmse(test_y[mask], test_pred[mask]),
            "residual_std": float(residual[mask].std(ddof=1)),
            "missing_distance_share": float((~distance_present[mask]).mean()),
            "rmse_distance_present": rmse(test_y[present], test_pred[present]),
        }
    )
print("\nRMSE by city (missing_distance_share and rmse_distance_present "
      "support the segment discussion):")
print(md(pd.DataFrame(city_rows)))

bands = pd.cut(distance, bins=[-np.inf, 3.0, 7.0, np.inf],
               labels=["short", "medium", "long"]).astype(object)
bands = bands.where(distance.notna(), "distance missing")
band_rows = []
for band in ["short", "medium", "long", "distance missing"]:
    mask = (bands == band).to_numpy()
    band_rows.append(
        {
            "distance_band": band,
            "n": int(mask.sum()),
            "rmse": rmse(test_y[mask], test_pred[mask]) if mask.any() else float("nan"),
            "residual_std": (
                float(residual[mask].std(ddof=1)) if mask.sum() > 1 else float("nan")
            ),
        }
    )
print("\nRMSE by distance band (short <= 3 km, medium 3-7 km, long > 7 km):")
print(md(pd.DataFrame(band_rows)))
print("\nRows with missing distance are excluded from the three bands and "
      "reported as their own row, as required.")

# --------------------------------------------------------------------------- #
heading("10. SAVED ARTEFACT")
Path("models").mkdir(exist_ok=True)
model_path = Path("models/eta_pipeline.joblib")
joblib.dump(final_pipe, model_path, compress=3)
model_size = model_path.stat().st_size
model_sha = sha256_file(model_path)
print(f"written: {model_path}  ({model_size} bytes = "
      f"{model_size / (1024 * 1024):.4f} MB)")
print(f"SHA-256: {model_sha}")

loaded = joblib.load(model_path)
sample = test.head(5).copy()
loaded_pred = loaded.predict(sample)
max_diff = float(np.max(np.abs(loaded_pred - test_pred[:5])))
print(f"reload check: predictions on five test rows match the in-memory "
      f"pipeline within {max_diff:.2e} min")
print(f"five-row predictions: {np.round(loaded_pred, 4).tolist()}")
assert model_size < 25 * 1024 * 1024, "artefact exceeds the 25 MB limit"
assert max_diff < 1e-9, "reloaded pipeline disagrees with the training pipeline"
print("artefact checks passed (size < 25 MB, reload identical, five rows predicted)")
print("\nDone. Part B Stage 1b complete.")
