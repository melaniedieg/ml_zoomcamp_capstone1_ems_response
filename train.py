"""Train the selected weighted residual XGBoost forecast on the hourly features.

    python train.py

The October–December 2024 holdout is used only for the final evaluation. The
saved artifact contains the fitted preprocessing pipeline, residual estimator,
input feature names, and the historical baseline feature needed at prediction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from prepare_data import CATEGORICAL_FEATURES, META_COLUMNS


BASELINE_FEATURE = "borough_recent_response_24h"
SEASONAL_KEYS = ["borough", "hour", "day_of_week"]
TRAIN_END = "2024-09-30"  # exclude Sept 30 to leave time for labels to mature
TEST_START = "2024-10-01"


def make_model(feature_names):
    numerical = [col for col in feature_names if col not in CATEGORICAL_FEATURES]
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("numerical", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numerical),
    ])
    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", XGBRegressor(
            objective="reg:squarederror", n_estimators=300, max_depth=3,
            learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
            tree_method="hist", random_state=42, n_jobs=4,
        )),
    ])


def predict_response(model, features: pd.DataFrame) -> np.ndarray:
    """The estimator predicts a deviation; add the known 24-hour average back."""
    return features[BASELINE_FEATURE].to_numpy() + model.predict(features)


def evaluate(name, actual, predicted):
    return {
        "model": name,
        "MAE_seconds": float(mean_absolute_error(actual, predicted)),
        "RMSE_seconds": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def train_and_evaluate(data: pd.DataFrame):
    feature_names = [col for col in data.columns if col not in META_COLUMNS]
    if len(feature_names) != 32 or BASELINE_FEATURE not in feature_names:
        raise ValueError("Unexpected feature schema; rerun prepare_data.py")
    data = data.copy()
    data[CATEGORICAL_FEATURES] = data[CATEGORICAL_FEATURES].astype(str)

    train_mask = data["forecast_local"] < TRAIN_END
    test_mask = data["forecast_local"] >= TEST_START
    train = data.loc[train_mask]
    test = data.loc[test_mask]
    X_train = train[feature_names]
    X_test = test[feature_names]
    y_train = train["target_response_seconds"]
    y_test = test["target_response_seconds"]

    weights = np.sqrt(train["target_incidents"].to_numpy())
    weights = weights / weights.mean()
    model = make_model(feature_names)
    model.fit(X_train, y_train - X_train[BASELINE_FEATURE], model__sample_weight=weights)

    seasonal = train.groupby(SEASONAL_KEYS)["target_response_seconds"].mean()
    keys = pd.MultiIndex.from_frame(test[SEASONAL_KEYS])
    seasonal_pred = seasonal.reindex(keys).fillna(y_train.mean()).to_numpy()
    metrics = [
        evaluate("Seasonal baseline", y_test, seasonal_pred),
        evaluate("Rolling 24h baseline", y_test, X_test[BASELINE_FEATURE]),
        evaluate("Final residual XGBoost", y_test, predict_response(model, X_test)),
    ]
    bundle = {
        "model": model,
        "features": feature_names,
        "categorical_features": CATEGORICAL_FEATURES,
        "baseline_feature": BASELINE_FEATURE,
    }
    return bundle, metrics, len(train), len(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/hourly_features.parquet"))
    parser.add_argument("--model", type=Path, default=Path("models/ems_hourly_model.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("models/test_metrics.json"))
    args = parser.parse_args()
    bundle, metrics, train_rows, test_rows = train_and_evaluate(pd.read_parquet(args.features))
    print(f"Training rows: {train_rows:,}; holdout rows: {test_rows:,}")
    print(pd.DataFrame(metrics).round(3).to_string(index=False))
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.model)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved model to {args.model}; metrics to {args.metrics}")


if __name__ == "__main__":
    main()
