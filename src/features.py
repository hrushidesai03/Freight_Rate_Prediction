"""Feature engineering for the freight rate model.
pickup_lat/lon and delivery_lat/lon are intentionally not used here - at
least two cities in this dataset (Shreveport, Allentown) have corrupted
coordinates that place them on top of a different city. distance is
reliable and used directly instead."""


from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_COLS = ["pickup", "delivery", "route", "equipment"]

NUMERIC_FEATURES = [
    "distance", "log_distance", "weight", "log_weight",
    "market_index", "quote_signal", "market_index_missing", "weight_was_missing",
    "month", "day_of_week", "day_of_year", "is_weekend", "doy_sin", "doy_cos",
]
CATEGORICAL_FREQ_FEATURES = [c + "_freq" for c in CATEGORICAL_COLS]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FREQ_FEATURES


def engineer(df):
    df = df.copy()

    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    angle = 2 * np.pi * df["day_of_year"] / 365.25
    df["doy_sin"] = np.sin(angle)
    df["doy_cos"] = np.cos(angle)

    df["log_distance"] = np.log1p(df["distance"])
    df["log_weight"] = np.log1p(df["weight"])

    df["route"] = df["pickup"] + " -> " + df["delivery"]
    return df


def frequency_encode(train_df, other_dfs, cols=CATEGORICAL_COLS):
    """Encode categoricals by how often they appear in train_df.
    Fits only on train_df so validation data can't leak its own frequencies
    back into the encoding. """

    encoders = {}
    train_df = train_df.copy()
    outs = [df.copy() for df in other_dfs]

    for col in cols:
        freq = train_df[col].value_counts(normalize=True)
        encoders[col] = freq
        train_df[col + "_freq"] = train_df[col].map(freq).fillna(0.0)
        for df in outs:
            df[col + "_freq"] = df[col].map(freq).fillna(0.0)

    return train_df, outs, encoders


if __name__ == "__main__":
    from preprocess import load_raw, clean

    train = load_raw("data/train_test.csv")
    cleaned, _, _ = clean(train)
    feats = engineer(cleaned)
    encoded, _, _ = frequency_encode(feats, [])
    print(encoded[ALL_FEATURES].head())
    print(encoded[ALL_FEATURES].isna().sum().sum(), "total NaNs in feature set")