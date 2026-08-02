""" Compare candidate models with time-based CV, then fit and save the winner.
train_test.csv covers Jan-Oct 2025; the real validation.csv is Nov-Dec, a
period the model never trains on. Random splitting would let a model see
"future" months during training, which doesn't match how it's actually
used - so validation here is walk-forward: train on an expanding block of
months, test on the next one.
posted_rate is right-skewed (median ~2000, max ~25000), so models are
trained on log1p(posted_rate) and predictions are converted back with
expm1 before scoring, to stop a handful of extreme fares from dominating
the loss. """
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from features import ALL_FEATURES, engineer, frequency_encode
from preprocess import clean, load_raw

CV_FOLDS = [
    (range(1, 7), 7),
    (range(1, 8), 8),
    (range(1, 9), 9),
    (range(1, 10), 10),
]


def build_models():
    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=150, max_depth=10, min_samples_leaf=10,
            n_jobs=-1, random_state=42,
        ),
    }
    from lightgbm import LGBMRegressor
    models["lightgbm"] = LGBMRegressor(
        n_estimators=600, learning_rate=0.03, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1,
    )
    return models


def prepare_fold(train_raw, val_raw):
    train_clean, w_med, m_med = clean(train_raw)
    val_clean, _, _ = clean(val_raw, weight_medians=w_med, market_index_median=m_med)
    train_enc, [val_enc], _ = frequency_encode(engineer(train_clean), [engineer(val_clean)])
    return train_enc, val_enc


def evaluate(model, train_enc, val_enc):
    X_train = train_enc[ALL_FEATURES]
    y_train = np.log1p(train_enc["posted_rate"])
    X_val = val_enc[ALL_FEATURES]
    y_val = val_enc["posted_rate"]

    model.fit(X_train, y_train)
    pred = np.expm1(model.predict(X_val))
    rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
    mae = float(mean_absolute_error(y_val, pred))
    return rmse, mae


def run_cv(full_train):
    models = build_models()
    fold_scores = {name: [] for name in models}

    for train_months, val_month in CV_FOLDS:
        fold_train = full_train[full_train["date"].dt.month.isin(train_months)]
        fold_val = full_train[full_train["date"].dt.month == val_month]
        train_enc, val_enc = prepare_fold(fold_train, fold_val)

        for name, model in models.items():
            rmse, mae = evaluate(model, train_enc, val_enc)
            fold_scores[name].append({"rmse": rmse, "mae": mae})

    return {
        name: {
            "mean_rmse": float(np.mean([f["rmse"] for f in folds])),
            "mean_mae": float(np.mean([f["mae"] for f in folds])),
            "folds": folds,
        }
        for name, folds in fold_scores.items()
    }


def main():
    full_train = load_raw("data/train_test.csv")

    print("Running time-based CV...")
    cv_results = run_cv(full_train)
    for name, res in sorted(cv_results.items(), key=lambda kv: kv[1]["mean_rmse"]):
        print(f"{name:>18s}  RMSE={res['mean_rmse']:.2f}  MAE={res['mean_mae']:.2f}")

    best_name = min(cv_results, key=lambda k: cv_results[k]["mean_rmse"])
    print(f"Selected: {best_name}")

    Path("models").mkdir(exist_ok=True)
    with open("models/cv_results.json", "w") as f:
        json.dump(cv_results, f, indent=2)

    train_clean, weight_medians, market_index_median = clean(full_train)
    train_enc, _, encoders = frequency_encode(engineer(train_clean), [])

    final_model = build_models()[best_name]
    final_model.fit(train_enc[ALL_FEATURES], np.log1p(train_enc["posted_rate"]))

    joblib.dump({
        "model": final_model,
        "model_name": best_name,
        "encoders": encoders,
        "weight_medians": weight_medians,
        "market_index_median": market_index_median,
        "features": ALL_FEATURES,
    }, "models/final_model.joblib")
    print("Saved models/final_model.joblib")


if __name__ == "__main__":
    main()