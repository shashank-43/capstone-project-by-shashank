"""Feature engineering shared by every Part B model and by the serving API.

``build_features`` is deliberately a plain function of a DataFrame and a
precomputed frequency-count dictionary. It becomes the *first* step of every
saved pipeline via ``FunctionTransformer(build_features, kw_args=...)``, so the
training and serving paths cannot drift apart. Nothing is learned from the
target here: the restaurant frequency counts use no label, and all imputation,
scaling and one-hot fitting happens in the ``ColumnTransformer`` that follows.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FunctionTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "delivery_time_min"
CANCEL_TARGET = "cancelled"
SEED = 42
ETA_VAL_SIZE = 0.2

# Explicit feature lists: the target and every post-outcome column are absent.
NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "distance_x_rain",
    "distance_x_heavy_rain",
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

DISTANCE_BINS = [-np.inf, 3.0, 7.0, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]
PEAK_HOURS = (19, 21)

# Leakage register used by the Stage 1 report. Values: (available at estimate time?, decision, reason).
LEAKAGE_REGISTER = {
    "order_id": (True, "excluded", "Identifier, not a predictor; would memorise order numbers."),
    "customer_id": (True, "excluded", "Identifier; the rating-panel user_id is a different id space."),
    "order_ts": (True, "transformed", "Only hour-derived features are kept; the raw string is not a model input."),
    "cancelled": (False, "excluded", "Outcome decided after delivery; using it would leak the future."),
    "refund_issued": (False, "excluded", "Recorded after the outcome; deliberately leaky in the generator."),
    "delivery_time_min": (False, "excluded", "The regression target itself."),
    "is_value_outlier": (True, "excluded", "Audit flag derived from order_value_inr; redundant with the raw value."),
    "prep_time_min": (True, "kept", "Kitchen's quoted prep time is known when the ETA is shown."),
    "rider_load": (True, "kept", "Rider's already-assigned order count is known at dispatch time."),
}

# Cancellation-specific decisions. The two post-outcome columns look extremely
# predictive in this dataset, which is exactly why they must be excluded: a
# cancellation-risk score is needed at order time, before either exists.
CANCEL_LEAKAGE_REGISTER = {
    "cancelled": (
        False,
        "excluded",
        "The target itself; a cancellation is decided after the order is placed.",
    ),
    "refund_issued": (
        False,
        "excluded",
        "Written only after a cancellation; in this dataset it is a perfect leak.",
    ),
    "delivery_time_min": (
        False,
        "excluded",
        "Observed only after delivery, so unavailable when the risk score is needed.",
    ),
    "prep_time_min": (
        True,
        "kept",
        "The kitchen's quoted prep time is known when the order is accepted.",
    ),
    "rider_load": (
        True,
        "kept",
        "The rider's already-assigned order count is known at dispatch time.",
    ),
    "order_id": (True, "excluded", "Identifier, not a predictor; would memorise orders."),
    "customer_id": (
        True,
        "excluded",
        "Identifier; the rating-panel user_id belongs to a different id space.",
    ),
    "is_value_outlier": (
        True,
        "excluded",
        "Audit flag derived from order_value_inr; redundant with the raw value.",
    ),
}

ISO_FORMAT = "ISO8601"
DAY_FIRST_FORMAT = "%d/%m/%Y %H:%M"


@lru_cache(maxsize=1)
def _restaurant_lookup() -> pd.DataFrame:
    """Read restaurants.csv once per process; it is a small static lookup."""
    return pd.read_csv("data/restaurants.csv").set_index("restaurant_id")


def _parse_order_ts(values: pd.Series) -> pd.Series:
    """Parse the two timestamp formats that appear in the raw data."""
    text = values.astype(str).str.strip()
    parsed = pd.to_datetime(text, format=ISO_FORMAT, errors="coerce")
    leftovers = parsed.isna()
    if leftovers.any():
        parsed.loc[leftovers] = pd.to_datetime(
            text.loc[leftovers], format=DAY_FIRST_FORMAT, errors="coerce"
        )
    return parsed


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Return a feature frame for ETA/cancellation models.

    Parameters
    ----------
    df:
        A split of ``data/train.csv`` / ``data/test.csv`` (or one API request
        rendered as a one-row frame). Missing values are allowed here; the
        ``ColumnTransformer`` in the pipeline imputes them on training folds.
    freq_counts:
        ``train['restaurant_id'].value_counts().to_dict()`` computed once on the
        training set. Absent ids map to 0. Counts use no target, so computing
        them once on the full training set is safe; they are stored inside the
        saved pipeline and never recomputed from incoming requests.
    """
    out = df.copy()
    rest = _restaurant_lookup()

    # Static restaurant attributes, joined by the order's restaurant_id.
    for col in ("cuisine", "rating", "avg_prep_min", "price_tier"):
        out[col] = rest[col].reindex(out["restaurant_id"]).to_numpy()

    # Time-of-day features. Cyclical encoding avoids the false 23 -> 0 jump.
    ts = _parse_order_ts(out["order_ts"])
    hour = ts.dt.hour.astype(float)
    out["hour"] = hour
    out["is_peak_hour"] = ((hour >= PEAK_HOURS[0]) & (hour <= PEAK_HOURS[1])).astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # Training-only frequency encoding; unseen restaurant ids get count 0.
    out["restaurant_freq"] = (
        out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    # Interactions: rain hurts long trips more than short ones.
    distance = pd.to_numeric(out["distance_km"], errors="coerce")
    out["distance_x_rain"] = distance * out["weather"].eq("rain").astype(float)
    out["distance_x_heavy_rain"] = distance * out["weather"].eq("heavy_rain").astype(float)

    # Binned feature; missing distance becomes its own explicit level.
    out["distance_band"] = (
        pd.cut(distance, bins=DISTANCE_BINS, labels=DISTANCE_LABELS)
        .astype(object)
        .fillna("missing")
    )
    return out


def make_preprocessor(drop_first: bool = False) -> ColumnTransformer:
    """Impute, scale numeric and one-hot encode categorical columns.

    The linear family uses ``drop="first"`` to avoid the dummy-variable trap
    (all dummies plus an intercept are rank deficient). Trees may keep the full
    one-hot encoding and are not harmed by scaling.
    """
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first" if drop_first else None,
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(model, freq_counts: dict, drop_first: bool = False) -> Pipeline:
    """The single code path used for training, CV, tuning and serving."""
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}),
            ),
            ("prep", make_preprocessor(drop_first=drop_first)),
            ("model", model),
        ]
    )


def eta_validation_split(
    n_rows: int, val_size: float = ETA_VAL_SIZE, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Return the single positional 80/20 ETA split reused by every run.

    One split is defined once and never re-drawn: random forest OOB scoring,
    XGBoost early stopping, and every ``val_rmse`` in the experiment log all use
    exactly these rows. The test split is never part of it.
    """
    fit_idx, val_idx = train_test_split(
        np.arange(n_rows), test_size=val_size, random_state=seed, shuffle=True
    )
    return np.sort(fit_idx), np.sort(val_idx)
