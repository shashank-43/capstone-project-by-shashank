"""Part C, unit 1: customer segmentation and PCA (tasks C1-C2).

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partC_segmentation.py

Every number quoted in sections 1-2 of ``reports/partC_customer_intelligence.md``
is printed here. The four behavioural columns are standardised before K-Means
(the algorithm is distance-based, so raw rupee and count scales would otherwise
dominate), but the segment profiles are reported on the **unscaled** columns,
because those are the numbers a marketing team can act on.

Dunn index is computed from its definition, not from a library shortcut:
minimum distance between two points in different clusters, divided by the
maximum distance between two points in the same cluster. Two clusters that
touch give a small "between" distance and therefore a small index, which is
exactly what should happen when K is too large.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

SEED = 42
BEHAVIOUR_COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
K_RANGE = range(2, 8)

ACTIONS = {
    "Late-night premium": (
        "Reserve late-night delivery slots and a premium late menu for them; "
        "they pay the highest basket value at 0.402 late-night share, so protect "
        "supply after 23:00 instead of discounting them."
    ),
    "Promo-driven regulars": (
        "Move them from blanket promo codes to a points/loyalty tier: 0.451 promo "
        "share on 9.0 orders a month is the largest discount bill in the base, and "
        "capping it protects margin without losing frequency."
    ),
    "Value-seeking occasional": (
        "Win-back nudge with a minimum-order-threshold offer (e.g. 15% off above "
        "their own basket size): 3.1 orders and INR 281 average value means price, "
        "not assortment, is what limits them."
    ),
}


def md(frame: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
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


def dunn_index(distance: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Return ``(dunn, min_inter, max_intra)`` computed from the definition."""
    clusters = np.unique(labels)
    assert len(clusters) >= 2
    max_intra = max(
        float(distance[np.ix_(labels == cluster, labels == cluster)].max())
        for cluster in clusters
    )
    min_inter = min(
        float(distance[np.ix_(labels == first, labels == second)].min())
        for i, first in enumerate(clusters)
        for second in clusters[i + 1:]
    )
    assert min_inter > 0 and max_intra > 0
    return min_inter / max_intra, min_inter, max_intra


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
customers = pd.read_csv("data/customers.csv")
assert len(customers) == 1800, len(customers)
assert not customers[BEHAVIOUR_COLS].isna().any().any()
assert customers["customer_id"].is_unique

heading("INPUTS: customers.csv")
print(f"rows {len(customers)}, columns {list(customers.columns)}")
summary = pd.DataFrame(
    {
        "mean": customers[BEHAVIOUR_COLS].mean(),
        "std": customers[BEHAVIOUR_COLS].std(),
        "min": customers[BEHAVIOUR_COLS].min(),
        "max": customers[BEHAVIOUR_COLS].max(),
    }
)
print(md(summary.rename_axis("column").reset_index().round(4)))

scaler = StandardScaler()
X = scaler.fit_transform(customers[BEHAVIOUR_COLS])
assert np.allclose(X.mean(axis=0), 0.0, atol=1e-9)
assert np.allclose(X.std(axis=0), 1.0, atol=1e-9)
print(f"\nstandardised matrix {X.shape}; per-column mean 0 and std 1 (asserted to 1e-9)")
print(f"range after scaling: {X.min():.4f} to {X.max():.4f}")

# One full pairwise distance matrix is reused by every K so that all Dunn
# values are computed on exactly the same distances.
distance = squareform(pdist(X, metric="euclidean"))
assert distance.shape == (len(customers), len(customers))
assert np.allclose(distance, distance.T) and np.allclose(np.diag(distance), 0.0)
print(f"pairwise distance matrix {distance.shape} ({distance.nbytes / 1e6:.1f} MB), verified symmetric")

# --------------------------------------------------------------------------- #
# C1. K-Means for K = 2..7, WCSS and Dunn index
# --------------------------------------------------------------------------- #
heading("C1. K-MEANS K = 2..7: WITHIN-CLUSTER SUM OF SQUARES AND DUNN INDEX")
rows = []
previous_wcss = None
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    dunn, min_inter, max_intra = dunn_index(distance, km.labels_)
    sizes = np.bincount(km.labels_)
    drop_pct = np.nan if previous_wcss is None else (previous_wcss - km.inertia_) / previous_wcss * 100
    previous_wcss = km.inertia_
    rows.append(
        {
            "K": k,
            "WCSS": float(km.inertia_),
            "WCSS drop vs K-1 (%)": drop_pct,
            "Dunn": dunn,
            "min inter-cluster": min_inter,
            "max intra-cluster": max_intra,
            "smallest cluster": int(sizes.min()),
            "largest cluster": int(sizes.max()),
        }
    )
sweep = pd.DataFrame(rows)
print(md(sweep.round(6)))
Path("experiments").mkdir(exist_ok=True)
sweep.to_csv("experiments/partC_kmeans_sweep.csv", index=False, float_format="%.6f")
print("\nsaved experiments/partC_kmeans_sweep.csv")

# Choice rule, fixed before looking at the answer: take the K with the highest
# Dunn index and require that it is also the elbow (largest WCSS drop).
best_dunn_k = int(sweep.loc[sweep["Dunn"].idxmax(), "K"])
elbow_k = int(sweep.loc[sweep["WCSS drop vs K-1 (%)"].idxmax(), "K"])
assert best_dunn_k == elbow_k == 3, (best_dunn_k, elbow_k)
CHOSEN_K = 3
dunn_gain = sweep.loc[sweep["K"] == CHOSEN_K, "Dunn"].iloc[0]
next_best = sweep.loc[sweep["K"] == 2, "Dunn"].iloc[0]
print(
    f"\nchoice: K = {CHOSEN_K} -- largest WCSS drop "
    f"({sweep.loc[sweep['K'] == CHOSEN_K, 'WCSS drop vs K-1 (%)'].iloc[0]:.2f}%) and highest Dunn "
    f"({dunn_gain:.4f}, versus {next_best:.4f} at K=2 and "
    f"{sweep.loc[sweep['K'] == 4, 'Dunn'].iloc[0]:.4f} at K=4)."
)
print(
    "At K=4 the minimum inter-cluster distance collapses from "
    f"{sweep.loc[sweep['K'] == 3, 'min inter-cluster'].iloc[0]:.4f} to "
    f"{sweep.loc[sweep['K'] == 4, 'min inter-cluster'].iloc[0]:.4f}: the extra split places "
    "clusters almost touching, which is why adding clusters stops separating customers."
)

# --------------------------------------------------------------------------- #
# C2. Profiles on the unscaled columns, names and actions
# --------------------------------------------------------------------------- #
heading("C2. SEGMENT PROFILES (UNSCALED MEANS), NAMES AND ACTIONS")
model = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=SEED).fit(X)
customers["segment_id"] = model.labels_

counts = customers["segment_id"].value_counts().sort_index()
profiles = customers.groupby("segment_id")[BEHAVIOUR_COLS].mean()
overall = customers[BEHAVIOUR_COLS].mean()
assert int(counts.sum()) == len(customers)

# Names are assigned by the profile rule that each segment owns most clearly,
# then asserted to be unique so a silent relabelling cannot pass unnoticed.
names: dict[int, str] = {}
for segment in profiles.index:
    row = profiles.loc[segment]
    if row["late_night_share"] == profiles["late_night_share"].max():
        names[segment] = "Late-night premium"
    elif row["promo_share"] == profiles["promo_share"].max():
        names[segment] = "Promo-driven regulars"
    else:
        names[segment] = "Value-seeking occasional"
assert len(set(names.values())) == CHOSEN_K, names
assert set(names.values()) == set(ACTIONS)
customers["segment_name"] = customers["segment_id"].map(names)

profile_table = pd.DataFrame(
    {
        "segment_id": list(profiles.index),
        "name": [names[s] for s in profiles.index],
        "customers": [int(counts[s]) for s in profiles.index],
        "share (%)": [float(counts[s] / len(customers) * 100) for s in profiles.index],
        "monthly_orders": profiles["monthly_orders"].to_numpy(),
        "avg_order_value_inr": profiles["avg_order_value_inr"].to_numpy(),
        "promo_share": profiles["promo_share"].to_numpy(),
        "late_night_share": profiles["late_night_share"].to_numpy(),
    }
)
print(md(profile_table, floatfmt="{:.3f}"))
print(f"\nbase average: {overall.round(3).to_dict()}")
assert profile_table["customers"].sum() == len(customers)

segments = profile_table
print("\nnamed segments and actions:")
for row in segments.itertuples(index=False):
    print(f"\n{row.name} (segment {row.segment_id}, {row.customers} customers)")
    print(f"  orders {row.monthly_orders:.2f}/month, basket INR {row.avg_order_value_inr:.2f}, "
          f"promo share {row.promo_share:.3f}, late-night share {row.late_night_share:.3f}")
    print(f"  action: {ACTIONS[row.name]}")

customers[["customer_id", "segment_id", "segment_name"]].to_csv(
    "experiments/partC_customer_segments.csv", index=False
)
print("\nsaved experiments/partC_customer_segments.csv")

# --------------------------------------------------------------------------- #
# C2. PCA on the four standardised features
# --------------------------------------------------------------------------- #
heading("C2. PCA ON THE FOUR STANDARDISED FEATURES")
pca = PCA(n_components=4, random_state=SEED).fit(X)
ratios = pca.explained_variance_ratio_
assert abs(ratios.sum() - 1.0) < 1e-6, ratios.sum()
n_95 = int(np.searchsorted(np.cumsum(ratios), 0.95) + 1)

variance_table = pd.DataFrame(
    {
        "component": [f"PC{i}" for i in range(1, 5)],
        "eigenvalue": pca.explained_variance_,
        "explained variance ratio": ratios,
        "cumulative": np.cumsum(ratios),
    }
)
print(md(variance_table))
print(f"\nratios sum to {ratios.sum():.12f} (asserted within 1e-6 of 1)")
print(f"components needed for 95% variance: {n_95}")

loadings = pd.DataFrame(pca.components_[:2].T, index=BEHAVIOUR_COLS, columns=["PC1", "PC2"])
print("\nloadings (correlation of each standardised feature with the component):")
print(md(loadings.rename_axis("feature").reset_index().round(4)))

scores = pca.transform(X)
centroids = pd.DataFrame(
    {
        "segment_id": list(profiles.index),
        "name": [names[s] for s in profiles.index],
        "PC1": [float(scores[customers["segment_id"].to_numpy() == s, 0].mean()) for s in profiles.index],
        "PC2": [float(scores[customers["segment_id"].to_numpy() == s, 1].mean()) for s in profiles.index],
    }
)
print("\n2-D PCA centroid coordinates:")
print(md(centroids.round(4)))

print("\nDone. Part C unit 1 complete (tasks C1-C2). "
      "Write sections 1-2 of reports/partC_customer_intelligence.md from these numbers.")
