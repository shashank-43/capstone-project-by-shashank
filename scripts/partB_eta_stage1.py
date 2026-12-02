"""Part B, Stage 1a: ETA foundations, leakage register, linear and KNN models.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partB_eta_stage1.py

The test split is used once, for the baseline reporting figure only. Every model
choice in this script comes from training-set cross-validation.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor

from src.features import (
    CATEGORICAL_FEATURES,
    LEAKAGE_REGISTER,
    NUMERIC_FEATURES,
    SEED,
    TARGET,
    build_features,
    make_pipeline,
    make_preprocessor,
)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))


def md(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            cells.append(floatfmt.format(float(value)) if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y = train[TARGET].astype(float)
freq_counts = train["restaurant_id"].value_counts().to_dict()
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

# --------------------------------------------------------------------------- #
heading("1. FRAMING AND BASELINE")
baseline_prediction = float(y.mean())
baseline_test_rmse = rmse(test[TARGET], np.full(len(test), baseline_prediction))
target_rmse = 0.70 * baseline_test_rmse
print(f"target: {TARGET} | metric: RMSE (minutes) | rows: train {len(train)}, test {len(test)}")
print(f"baseline: predict the training mean {baseline_prediction:.6f} min for every order")
print(f"baseline TEST RMSE (reporting only): {baseline_test_rmse:.6f} min")
print(f"success threshold: 30% lower => final test RMSE <= {target_rmse:.6f} min")

# --------------------------------------------------------------------------- #
heading("2. LEAKAGE REGISTER")
leakage_rows = [
    {
        "column": col,
        "known_at_estimate_time": "yes" if available else "no",
        "decision": decision,
        "reason": reason,
    }
    for col, (available, decision, reason) in LEAKAGE_REGISTER.items()
]
print(md(pd.DataFrame(leakage_rows)))

# --------------------------------------------------------------------------- #
heading("3. FEATURE SPACE AND LINEAR DESIGN-MATRIX RANK")
feature_frame = build_features(train, freq_counts)
print(f"build_features: {train.shape[1]} input columns -> {feature_frame.shape[1]} columns")
print(f"numeric ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
print(f"categorical ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")

prep = make_preprocessor(drop_first=True)
X_design = prep.fit_transform(feature_frame)
names = [str(n) for n in prep.get_feature_names_out()]
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_design)), X_design])))
print(f"linear design matrix (no intercept) shape: {X_design.shape}")
print(f"np.linalg.matrix_rank([1, X]) = {rank}   |   X.shape[1] + 1 = {X_design.shape[1] + 1}")
assert rank == X_design.shape[1] + 1, "linear design matrix with intercept is rank deficient"
print("full rank confirmed: drop='first' removes the dummy-variable trap")

ohe = prep.named_transformers_["cat"].named_steps["onehot"]
baselines = {col: str(cats[0]) for col, cats in zip(CATEGORICAL_FEATURES, ohe.categories_)}

# --------------------------------------------------------------------------- #
heading("4. LINEAR REGRESSION AND KNN k SELECTION (5-FOLD CV, SEED 42)")
started = time.perf_counter()
linear_pipe = make_pipeline(LinearRegression(), freq_counts, drop_first=True)
linear_scores = -cross_val_score(
    linear_pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error"
)
print(
    f"LinearRegression CV RMSE: mean {linear_scores.mean():.6f}  "
    f"std {linear_scores.std():.6f}  folds {np.round(linear_scores, 4).tolist()}"
)

knn_rows = []
for k in range(3, 32, 2):
    pipe = make_pipeline(KNeighborsRegressor(n_neighbors=k), freq_counts, drop_first=False)
    scores = -cross_val_score(pipe, train, y, cv=cv, scoring="neg_root_mean_squared_error")
    knn_rows.append({"k": k, "cv_rmse_mean": scores.mean(), "cv_rmse_std": scores.std()})
knn_table = pd.DataFrame(knn_rows)
print("\nOdd k from 3 to 31:")
print(md(knn_table))
best_k = int(knn_table.loc[knn_table["cv_rmse_mean"].idxmin(), "k"])
print(f"\nbest k by lowest mean CV RMSE: {best_k}")
print(f"elapsed for all CV fits: {time.perf_counter() - started:.1f} s")

# --------------------------------------------------------------------------- #
heading("5. THREE LARGEST LINEAR COEFFICIENTS (DESCRIPTIVE, FULL TRAIN FIT)")
linear_pipe.fit(train, y)
coef = linear_pipe.named_steps["model"].coef_
top = np.argsort(np.abs(coef))[::-1][:3]
for i in top:
    name = names[i]
    magnitude = abs(float(coef[i]))
    prefix = next((c for c in CATEGORICAL_FEATURES if name.startswith(c + "_")), None)
    if prefix is not None:
        level = name[len(prefix) + 1 :]
        meaning = (
            f"{coef[i]:+.4f} min versus the dropped baseline category "
            f"'{prefix}={baselines[prefix]}' for level '{level}'"
        )
    else:
        meaning = f"{coef[i]:+.4f} min per 1 standard deviation of '{name}'"
    print(f"  |coef| {magnitude:.4f}  ->  {meaning}")

print("\nDone. Stage 1b (regularisation, trees, tuning, log, artefact) continues tomorrow.")
