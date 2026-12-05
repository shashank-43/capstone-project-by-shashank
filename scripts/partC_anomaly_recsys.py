"""Part C, unit 2: anomaly detection and item-based collaborative filtering.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partC_anomaly_recsys.py

Tasks C3-C5 of the brief. Every number quoted in sections 3-5 of
``reports/partC_customer_intelligence.md`` is printed here.

Anomaly detection works on the cleaned orders (train + test together, 11,960
rows) because an abnormal basket is a property of the order, not of a model
split. ``anomaly_truth.csv`` is used only for scoring, never to choose a method
or a contamination value.

Collaborative filtering follows the brief exactly: the 20% hold-out is scored
with similarities and user means fitted on the remaining 80%, and the final
top-5 lists are produced from a refit on all ratings (with the held-out ratings
treated as known, so those restaurants are excluded from the lists as already
rated).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import pairwise_distances

from src.cleaning import clean_orders, load_raw_orders

SEED = 42
ANOMALY_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
CONTAMINATIONS = [0.005, 0.01, 0.02]


def md(frame: pd.DataFrame, floatfmt: str = "{:.6f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            if pd.api.types.is_integer_dtype(frame[col]):
                cells.append(str(int(value)))
            elif pd.api.types.is_float_dtype(frame[col]):
                cells.append(floatfmt.format(float(value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def score_flags(flagged: np.ndarray, truth_mask: np.ndarray, name: str) -> dict:
    """Confusion cells and precision/recall/F1 of ``flagged`` against the truth."""
    flagged = np.asarray(flagged, dtype=bool)
    truth_mask = np.asarray(truth_mask, dtype=bool)
    tp = int((flagged & truth_mask).sum())
    fp = int((flagged & ~truth_mask).sum())
    fn = int((~flagged & truth_mask).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    denom = precision + recall
    f1 = 2 * precision * recall / denom if denom else 0.0
    return {
        "method": name,
        "flagged": int(flagged.sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "F1": f1,
    }


# --------------------------------------------------------------------------- #
# C3. Cleaned orders, median imputation, three detectors
# --------------------------------------------------------------------------- #
heading("C3. ANOMALY DETECTION ON CLEANED ORDERS (TRAIN + TEST TOGETHER)")
orders, cleaning_log = clean_orders(load_raw_orders())
assert len(orders) == 11960, len(orders)
assert orders["order_id"].is_unique, "order_id must identify one row"
print(f"cleaned orders: {len(orders)} rows; duplicate order_id: "
      f"{int(orders['order_id'].duplicated().sum())}")

missing_before = orders[ANOMALY_FEATURES].isna().sum()
medians = {col: float(orders[col].median()) for col in ANOMALY_FEATURES}
for col, value in medians.items():
    orders[col] = orders[col].fillna(value)
assert orders[ANOMALY_FEATURES].isna().sum().sum() == 0
print("missing cells before imputation (median of the combined cleaned set):")
print(missing_before.to_string())
print(f"medians used: {{'items': {medians['items']:.1f}, 'order_value_inr': {medians['order_value_inr']:.2f}, "
      f"'distance_km': {medians['distance_km']:.4f}, 'prep_time_min': {medians['prep_time_min']:.4f}, "
      f"'rider_load': {medians['rider_load']:.4f}}}")

truth = pd.read_csv("data/anomaly_truth.csv")
assert truth["order_id"].is_unique
unknown = set(truth["order_id"]) - set(orders["order_id"])
assert not unknown, f"truth ids missing from cleaned orders: {sorted(unknown)[:5]}"
truth_mask = orders["order_id"].isin(set(truth["order_id"])).to_numpy()
print(f"truth: {int(truth_mask.sum())} injected abnormal baskets of {len(orders)} rows "
      f"({truth_mask.mean() * 100:.4f}% base rate)")

value = orders["order_value_inr"].to_numpy(dtype=float)
value_mean, value_std = float(value.mean()), float(value.std(ddof=1))
z = (value - value_mean) / value_std
z_flags = np.abs(z) > 3.0

q1, q3 = np.percentile(value, [25, 75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
iqr_flags = (value < lower) | (value > upper)

iso = IsolationForest(contamination=0.01, random_state=SEED, n_estimators=100)
iso_flags = iso.fit_predict(orders[ANOMALY_FEATURES].to_numpy(dtype=float)) == -1

print(f"\nz-score rule: mean {value_mean:.6f}, std(ddof=1) {value_std:.6f}, "
      f"flagged |z| > 3 -> {int(z_flags.sum())}")
print(f"IQR rule: Q1 {q1:.6f}, Q3 {q3:.6f}, IQR {iqr:.6f}, fences "
      f"[{lower:.6f}, {upper:.6f}], flagged outside -> {int(iqr_flags.sum())}")
print(f"IsolationForest(contamination=0.01, seed 42, 100 trees) on "
      f"{ANOMALY_FEATURES} -> {int(iso_flags.sum())} flags")

table = pd.DataFrame(
    [
        score_flags(z_flags, truth_mask, "z-score |z|>3"),
        score_flags(iqr_flags, truth_mask, "IQR 1.5 fences"),
        score_flags(iso_flags, truth_mask, "IsolationForest 0.01"),
    ]
)
print("\nmethod comparison against anomaly_truth.csv:")
print(md(table, floatfmt="{:.6f}"))
table.to_csv("experiments/partC_anomaly_methods.csv", index=False, float_format="%.6f")

# A hand check of one row of the table, so the definition cannot drift silently.
first = table.iloc[0]
assert first["TP"] + first["FN"] == int(truth_mask.sum())
assert abs(first["precision"] - first["TP"] / first["flagged"]) < 1e-12
print("\nhand check: precision = TP / flagged for every row; TP + FN = "
      f"{int(truth_mask.sum())} for every row (asserted)")

# --------------------------------------------------------------------------- #
# C4. Contamination sensitivity
# --------------------------------------------------------------------------- #
heading("C4. ISOLATION FOREST CONTAMINATION SENSITIVITY")
sensitivity = []
for contamination in CONTAMINATIONS:
    flags = IsolationForest(
        contamination=contamination, random_state=SEED, n_estimators=100
    ).fit_predict(orders[ANOMALY_FEATURES].to_numpy(dtype=float)) == -1
    row = score_flags(flags, truth_mask, f"contamination={contamination}")
    row["contamination"] = contamination
    sensitivity.append(row)
sensitivity = pd.DataFrame(sensitivity)[
    ["contamination", "flagged", "TP", "FP", "FN", "precision", "recall", "F1"]
]
print(md(sensitivity, floatfmt="{:.6f}"))
sensitivity.to_csv("experiments/partC_anomaly_sensitivity.csv", index=False, float_format="%.6f")

skew = float(pd.Series(value).skew())
print(f"\nskewness of order_value_inr on the cleaned orders: {skew:.4f}")
print(f"share of rows above the IQR upper fence: {iqr_flags.mean() * 100:.4f}%; "
      f"above the z-score 3 boundary: {z_flags.mean() * 100:.4f}%")

# --------------------------------------------------------------------------- #
# C5. Item-based collaborative filtering
# --------------------------------------------------------------------------- #
heading("C5. ITEM-BASED COLLABORATIVE FILTERING")
interactions = pd.read_csv("data/interactions.csv")
assert interactions[["user_id", "restaurant_id", "rating"]].notna().all().all()
assert interactions.duplicated(["user_id", "restaurant_id"]).sum() == 0
n_users = interactions["user_id"].nunique()
n_items = interactions["restaurant_id"].nunique()
density = len(interactions) / (n_users * n_items)
print(f"ratings {len(interactions)}, users {n_users}, restaurants {n_items}")
print(f"matrix density {density:.6f}; sparsity {1 - density:.6f} "
      f"({1 - density:.2%} of the {n_users} x {n_items} cells are empty)")
print(f"rating distribution: {interactions['rating'].value_counts().sort_index().to_dict()}")

holdout = interactions.sample(frac=0.2, random_state=SEED)
train = interactions.drop(holdout.index)
assert len(train) + len(holdout) == len(interactions)
assert len(set(train.index) & set(holdout.index)) == 0
print(f"\nhold-out: {len(holdout)} ratings; training ratings: {len(train)}")


class ItemCF:
    """Item-item cosine similarity on user-centred ratings (unrated = 0)."""

    def __init__(self, ratings: pd.DataFrame) -> None:
        self.global_mean = float(ratings["rating"].mean())
        user_means = ratings.groupby("user_id")["rating"].mean()
        centred = ratings.assign(
            centred=ratings["rating"]
            - ratings["user_id"].map(user_means).to_numpy()
        )
        self.user_means = user_means
        self.user_ids = np.sort(ratings["user_id"].unique())
        self.item_ids = np.sort(ratings["restaurant_id"].unique())
        user_pos = {uid: i for i, uid in enumerate(self.user_ids)}
        item_pos = {iid: i for i, iid in enumerate(self.item_ids)}
        # Dense user x item matrix of centred ratings; unrated stays 0, which is
        # what the brief requires for the cosine similarity.
        matrix = np.zeros((len(self.user_ids), len(self.item_ids)))
        matrix[
            centred["user_id"].map(user_pos).to_numpy(),
            centred["restaurant_id"].map(item_pos).to_numpy(),
        ] = centred["centred"].to_numpy()
        self.matrix = matrix
        self.item_pos = item_pos
        # Cosine similarity between restaurant columns.
        self.sim = 1.0 - pairwise_distances(matrix.T, metric="cosine")
        np.fill_diagonal(self.sim, 0.0)
        self.rated_by_user: dict[int, list[tuple[int, float]]] = {}
        for uid, group in centred.groupby("user_id"):
            self.rated_by_user[int(uid)] = [
                (int(item), float(c)) for item, c in zip(group["restaurant_id"], group["centred"])
            ]

    def predict(self, user: int, item: int) -> float:
        """Neighbour rule from the brief, including all three fallbacks."""
        if user not in self.user_means.index:
            return self.global_mean
        user_mean = float(self.user_means.loc[user])
        if item not in self.item_pos:
            return user_mean
        rated = self.rated_by_user.get(int(user), [])
        if not rated:
            return user_mean
        item_col = self.item_pos[item]
        candidates = [
            (float(self.sim[item_col, self.item_pos[other]]), other, centred_value)
            for other, centred_value in rated
            if other in self.item_pos
            and float(self.sim[item_col, self.item_pos[other]]) > 0.0
        ]
        if not candidates:
            return user_mean
        # At most 10 neighbours, highest similarity first, ties -> smaller id.
        candidates.sort(key=lambda t: (-t[0], t[1]))
        neighbours = candidates[:10]
        numerator = sum(sim * centred_value for sim, _, centred_value in neighbours)
        denominator = sum(abs(sim) for sim, _, _ in neighbours)
        return user_mean + numerator / denominator


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


print("\nprediction rule: u_mean + sum(sim * centred_rating) / sum(|sim|) over at most "
      "10 positive-similarity neighbours (ties -> smaller restaurant_id); fallbacks "
      "to u_mean, then the global training mean.")

first_fit = ItemCF(train)
print(f"global training mean {first_fit.global_mean:.6f}; "
      f"users/items seen in training: {len(first_fit.user_ids)} / {len(first_fit.item_ids)}")

global_predictions = np.full(len(holdout), first_fit.global_mean)
item_predictions = np.array(
    [first_fit.predict(int(u), int(i)) for u, i in zip(holdout["user_id"], holdout["restaurant_id"])]
)
global_rmse = rmse(holdout["rating"].to_numpy(), global_predictions)
item_rmse = rmse(holdout["rating"].to_numpy(), item_predictions)
cold_users = int((~holdout["user_id"].isin(first_fit.user_means.index)).sum())
print(f"hold-out rows whose user has no training rating (global-mean fallback): {cold_users}")
print(f"RMSE global-mean predictor: {global_rmse:.6f}")
print(f"RMSE item-based predictor:  {item_rmse:.6f}")
assert item_rmse < global_rmse, (item_rmse, global_rmse)

rmse_table = pd.DataFrame(
    [
        {"predictor": "global training mean", "RMSE": global_rmse},
        {"predictor": "item-based CF", "RMSE": item_rmse},
    ]
)
print(md(rmse_table, floatfmt="{:.6f}"))

# --------------------------------------------------------------------------- #
# Refit on all ratings for the final top-5 lists.
# --------------------------------------------------------------------------- #
final_fit = ItemCF(interactions)
rated_everywhere: dict[int, set[int]] = (
    interactions.groupby("user_id")["restaurant_id"].apply(set).to_dict()
)
top5_rows = []
for user in (1, 2, 3):
    already = rated_everywhere.get(user, set())
    candidates = [
        item for item in final_fit.item_ids if item not in already
    ]
    scored = [(final_fit.predict(user, int(item)), int(item)) for item in candidates]
    # Order by predicted rating after rounding to 6 decimals; ties -> smaller id.
    scored.sort(key=lambda t: (-round(t[0], 6), t[1]))
    print(f"\nuser {user}: {len(already)} ratings in interactions.csv; "
          f"user mean {float(final_fit.user_means.get(user, final_fit.global_mean)):.6f}")
    print("  top-5 restaurants not yet rated: "
          + ", ".join(f"{item} (pred {pred:.6f})" for pred, item in scored[:5]))
    for rank, (pred, item) in enumerate(scored[:5], start=1):
        top5_rows.append(
            {"user_id": user, "rank": rank, "restaurant_id": item, "predicted_rating": pred}
        )

top5 = pd.DataFrame(top5_rows)
print("\ntop-5 table:")
print(md(top5, floatfmt="{:.6f}"))
top5.to_csv("experiments/partC_top5_recommendations.csv", index=False, float_format="%.6f")
Path("experiments").mkdir(exist_ok=True)

print("\nDone. Part C unit 2 complete (tasks C3-C5). "
      "Write sections 3-5 of reports/partC_customer_intelligence.md from these numbers.")
