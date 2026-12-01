"""Cleaning, splitting, outlier flagging and imputation for the orders table (Part A).

Every function here is deterministic and works on in-memory DataFrames; the runnable
entry point lives in ``scripts/partA_clean_and_audit.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Columns whose missing cells are reported after every cleaning stage.
MISSING_CHECK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]

# The raw file stores the same city under several spellings.
CITY_FIXES = {"Bangalore": "Bengaluru"}
EXPECTED_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]

# The two timestamp formats used in ``order_ts``. They must be parsed separately:
# a single "mixed" parse silently misreads one of them (see the report).
TS_FORMATS = ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M")

RAW_PATH = "data/orders.csv"


def load_raw_orders(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the deliberately dirty raw file.

    ``keep_default_na=False`` keeps the literal text ``"NA"`` in ``weather`` as a
    string so that step 2 of the cleaning can detect it; ``na_values=[""]`` still
    loads genuinely empty cells as missing.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df: pd.DataFrame, cols: list[str] = MISSING_CHECK_COLS) -> int:
    """Total number of missing cells across the audited columns."""
    return int(df[cols].isna().sum().sum())


def _stage(df: pd.DataFrame, step: str) -> dict:
    """One row of the cleaning log."""
    return {
        "step": step,
        "rows": int(len(df)),
        "missing_cells": missing_cells(df),
        "missing_by_column": {c: int(df[c].isna().sum()) for c in MISSING_CHECK_COLS},
    }


def _strip_strings(series: pd.Series) -> pd.Series:
    """Strip surrounding whitespace from string values only.

    ``Series.str.strip()`` would turn every non-string entry (e.g. the numeric
    ``order_value_inr`` values) into ``NaN``, so the mapping is explicit.
    """
    return series.map(lambda v: v.strip() if isinstance(v, str) else v)


def _parse_inr(value) -> float:
    """Turn ``"INR 1,240"`` or a bare number into a float."""
    if isinstance(value, str):
        return float(value.replace("INR", "").replace(",", "").strip())
    return float(value)


def clean_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the four cleaning steps in order and return ``(cleaned, log)``.

    The log is a DataFrame with one row per stage (raw + four steps) recording the
    row count and the number of missing cells across :data:`MISSING_CHECK_COLS`.
    """
    df = df.copy()
    log: list[dict] = [_stage(df, "0. raw file as loaded")]

    # --- Step 1: exact duplicate rows, keep first occurrence -------------------
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    log.append(_stage(df, f"1. drop exact duplicate rows (-{before - len(df)} rows)"))

    # --- Step 2: standardise strings ----------------------------------------
    for col in ("order_ts", "city", "weather", "payment_mode"):
        df[col] = _strip_strings(df[col])
    df["city"] = df["city"].str.title().replace(CITY_FIXES)
    # Text "NA" in weather is a real missing value, not a category.
    df["weather"] = df["weather"].where(df["weather"] != "NA", np.nan)
    log.append(_stage(df, "2. standardise strings; text 'NA' in weather -> missing"))

    # --- Step 3: correct types ----------------------------------------------
    df["order_value_inr"] = df["order_value_inr"].map(_parse_inr).astype(float)

    parsed = pd.to_datetime(df["order_ts"], format=TS_FORMATS[0], errors="coerce")
    second = parsed.isna()
    parsed.loc[second] = pd.to_datetime(
        df.loc[second, "order_ts"], format=TS_FORMATS[1], errors="coerce"
    )
    assert not parsed.isna().any(), "some order_ts rows matched neither known format"
    df["order_ts"] = parsed
    log.append(_stage(df, "3. parse order_value_inr text and order_ts (two formats)"))

    # --- Step 4: remove impossible values -----------------------------------
    zero_items = int((df["items"] == 0).sum())
    neg_distance = int((df["distance_km"] < 0).sum())
    df = df.loc[df["items"] != 0]
    df = df.loc[~((df["distance_km"] < 0))]
    df = df.reset_index(drop=True)
    log.append(
        _stage(
            df,
            f"4. drop impossible values (-{zero_items} items==0, -{neg_distance} distance<0)",
        )
    )

    return df, pd.DataFrame(log)


def assert_clean_orders(df: pd.DataFrame) -> None:
    """Loudly assert every invariant the brief requires after cleaning."""
    assert not df.duplicated().any(), "duplicate rows remain after cleaning"
    assert sorted(df["city"].unique().tolist()) == EXPECTED_CITIES, sorted(
        df["city"].unique().tolist()
    )
    assert int(df["items"].min()) >= 1, "items < 1 survived cleaning"
    present_distance = df["distance_km"].dropna()
    assert (present_distance > 0).all(), "non-positive distance survived cleaning"
    assert df["order_ts"].notna().all(), "unparsed order_ts survived cleaning"
    lo = pd.Timestamp("2026-01-01 00:00")
    hi = pd.Timestamp("2026-04-30 23:59")
    assert df["order_ts"].between(lo, hi).all(), "order_ts outside the expected window"
    assert pd.api.types.is_float_dtype(df["order_value_inr"]), "order_value_inr is not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr has missing values"


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame, column: str = "order_value_inr"
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add ``is_value_outlier`` using IQR fences computed on the training set only."""
    clean = train[column].dropna()
    q1, q3 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    fences = {"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper}

    out_train, out_test = train.copy(), test.copy()
    for frame in (out_train, out_test):
        flag = (frame[column] < lower) | (frame[column] > upper)
        frame["is_value_outlier"] = flag.astype(int)
    return out_train, out_test, fences


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Impute with train-only statistics (median for numeric, mode for weather)."""
    numeric = ["distance_km", "prep_time_min", "rider_load"]
    medians = {c: float(train[c].median()) for c in numeric}
    weather_mode = str(train["weather"].mode().iloc[0])

    out_train, out_test = train.copy(), test.copy()
    for frame in (out_train, out_test):
        for col, value in medians.items():
            frame[col] = frame[col].fillna(value)
        frame["weather"] = frame["weather"].fillna(weather_mode)

    for frame, name in ((out_train, "train"), (out_test, "test")):
        assert missing_cells(frame) == 0, f"{name} still has missing cells after imputation"
    return out_train, out_test, {"medians": medians, "weather_mode": weather_mode}
