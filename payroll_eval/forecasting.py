"""Point-in-time lag features and a chronological development protocol."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import validate_forecasts

FEATURES = ["lag2_ratio", "lag3_ratio", "trend", "month_sin", "month_cos", "december", "january"]
TRAIN_END, VALIDATION_END = "2023-06", "2023-12"


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    validate_forecasts(frame)
    rows = frame.sort_values(["company_id", "month"]).copy()
    group = rows.groupby("company_id")["gross_payroll"]
    for lag in (1, 2, 3):
        rows[f"lag{lag}"] = group.shift(lag)
    rows = rows.dropna(subset=["lag1", "lag2", "lag3"]).copy()
    rows["lag2_ratio"] = rows.lag2 / rows.lag1
    rows["lag3_ratio"] = rows.lag3 / rows.lag1
    rows["trend"] = rows.lag1 / rows.lag2 - 1
    month = pd.to_datetime(rows.month).dt.month
    rows["month_sin"] = np.sin(2*np.pi*month/12)
    rows["month_cos"] = np.cos(2*np.pi*month/12)
    rows["december"] = (month == 12).astype(int)
    rows["january"] = (month == 1).astype(int)
    # The target ratio is NEVER included in model input FEATURES.
    rows["target_ratio"] = rows.gross_payroll / rows.lag1
    return rows


def split_by_time(rows: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    train = rows.loc[rows.month <= TRAIN_END].copy()
    validation = rows.loc[(rows.month > TRAIN_END) & (rows.month <= VALIDATION_END)].copy()
    test = rows.loc[rows.month > VALIDATION_END].copy()
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("Training, validation and test periods must all contain observations.")
    assert train.month.max() < validation.month.min() <= validation.month.max() < test.month.min()
    return train, validation, test


def error_metrics(actual, predicted) -> dict:
    return {"mae_ngn": float(mean_absolute_error(actual, predicted)),
            "rmse_ngn": float(root_mean_squared_error(actual, predicted))}


def candidate_models(seed: int) -> dict:
    # Fixed development grid, specified before the test set is evaluated.
    candidates = {f"ridge_alpha_{alpha}": make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                  for alpha in (0.1, 1.0, 10.0)}
    for depth in (4, 8):
        candidates[f"random_forest_depth_{depth}"] = RandomForestRegressor(
            n_estimators=120, max_depth=depth, min_samples_leaf=8,
            random_state=seed, n_jobs=1)
    return candidates


def forecast_experiment(frame: pd.DataFrame, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    rows = build_features(frame)
    train, validation, test = split_by_time(rows)
    candidates = candidate_models(seed)
    validation_scores = {}
    for name, model in candidates.items():
        model.fit(train[FEATURES], train.target_ratio)
        prediction = np.maximum(model.predict(validation[FEATURES]) * validation.lag1, 0)
        validation_scores[name] = error_metrics(validation.gross_payroll, prediction)
    selected = min(validation_scores, key=lambda n: validation_scores[n]["mae_ngn"])
    model = candidates[selected]
    development = pd.concat([train, validation])
    model.fit(development[FEATURES], development.target_ratio)
    predictions = test[["company_id", "month", "currency", "gross_payroll"]].copy()
    predictions["previous_month"] = test.lag1
    predictions["rolling_mean_3"] = test[["lag1", "lag2", "lag3"]].mean(axis=1)
    predictions["selected_ml"] = np.maximum(model.predict(test[FEATURES]) * test.lag1, 0)
    validation_baselines = {
        "previous_month": error_metrics(validation.gross_payroll, validation.lag1),
        "rolling_mean_3": error_metrics(validation.gross_payroll, validation[["lag1", "lag2", "lag3"]].mean(axis=1)),
        "selected_ml": validation_scores[selected],
    }
    recommended = min(validation_baselines, key=lambda n: validation_baselines[n]["mae_ngn"])
    test_scores = {name: error_metrics(predictions.gross_payroll, predictions[name])
                   for name in ("previous_month", "rolling_mean_3", "selected_ml")}
    by_month = []
    for month, part in predictions.groupby("month"):
        for name in test_scores:
            by_month.append({"month": month, "method": name, **error_metrics(part.gross_payroll, part[name])})
    return {
        "selected_ml": selected, "recommended_from_validation": recommended,
        "selection_metric": "validation MAE, not test performance",
        "validation_candidates": validation_scores, "validation_methods": validation_baselines,
        "test_metrics": test_scores, "monthly_test_metrics": by_month,
        "splits": {name: {"rows": len(part), "first_month": part.month.min(), "last_month": part.month.max()}
                   for name, part in [("train", train), ("validation", validation), ("test", test)]},
        "features": FEATURES,
        "protocol": "One-month-ahead forecasts for known companies. Each test month uses only earlier observed payroll; model weights are fixed after the development refit. This is not a fixed-origin 12-month forecast or a new-company test.",
    }, predictions
