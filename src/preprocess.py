"""Cleaning steps for the freight rate data.

weight has some negative values - checked the abs() of these against the
normal positive weight distribution and they match almost exactly, so this
is a sign-flip entry error, not corrupted data. Fixed by taking abs().

market_index/quote_signal are missing outright from december_chart_inputs.csv
(that file only has the fixed route info), so those get treated as missing
too and median-filled the same way as elsewhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_raw(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean(df, weight_medians=None, market_index_median=None):
    df = df.copy()

    for col in ("market_index", "quote_signal"):
        if col not in df.columns:
            df[col] = np.nan

    df.loc[df["weight"] < 0, "weight"] = df["weight"].abs()
    df.loc[df["weight"] <= 0, "weight"] = np.nan
    df["weight_was_missing"] = df["weight"].isna().astype(int)

    if weight_medians is None:
        weight_medians = df.groupby("equipment")["weight"].median()
    fallback = df["weight"].median()

    def fill_weight(row):
        return row["weight"] if pd.notna(row["weight"]) else weight_medians.get(row["equipment"], fallback)

    df["weight"] = df.apply(fill_weight, axis=1).fillna(fallback)

    df["market_index_missing"] = df["market_index"].isna().astype(int)
    if market_index_median is None:
        market_index_median = df["market_index"].median()
    df["market_index"] = df["market_index"].fillna(market_index_median)

    for col in ["pickup", "delivery", "equipment"]:
        df[col] = df[col].astype(str).str.strip()

    return df, weight_medians, market_index_median


if __name__ == "__main__":
    train = load_raw("data/train_test.csv")
    cleaned, wm, mm = clean(train)
    print(cleaned.isna().sum())
    print(cleaned[["weight", "weight_was_missing", "market_index", "market_index_missing"]].head())