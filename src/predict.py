"""Score validation.csv and december_chart_inputs.csv with the saved model."""


from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import engineer
from preprocess import clean, load_raw

def apply_encoders(df, encoders):
    df = df.copy()
    for col, freq in encoders.items():
        df[col + "_freq"] = df[col].map(freq).fillna(0.0)
    return df


def score(df_raw, bundle):
    cleaned, _, _ = clean(
        df_raw,
        weight_medians=bundle["weight_medians"],
        market_index_median=bundle["market_index_median"],
    )
    feats = engineer(cleaned)
    feats = apply_encoders(feats, bundle["encoders"])
    log_pred = bundle["model"].predict(feats[bundle["features"]])
    return np.expm1(log_pred)


def main():
    bundle = joblib.load("models/final_model.joblib")
    print(f"loaded model: {bundle['model_name']}")

    Path("outputs").mkdir(exist_ok=True)

    validation = load_raw("data/validation.csv")
    predicted_rate = score(validation, bundle)
    predictions = pd.DataFrame({
        "load_id": validation["load_id"],
        "predicted_rate": np.round(predicted_rate, 2),
    })
    predictions.to_csv("outputs/validation_predictions.csv", index=False)
    print(f"wrote {len(predictions)} rows to outputs/validation_predictions.csv")

    december = pd.read_csv("data/december_chart_inputs.csv")
    december_raw = december.drop(columns=["predicted_rate"]).copy()
    december_raw["date"] = pd.to_datetime(december_raw["date"])
    december["predicted_rate"] = np.round(score(december_raw, bundle), 2)
    december.to_csv("outputs/december_chart_inputs.csv", index=False)
    print(f"wrote {len(december)} rows to outputs/december_chart_inputs.csv")


if __name__ == "__main__":
    main()