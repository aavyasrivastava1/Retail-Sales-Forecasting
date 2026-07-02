"""Baseline forecasting models for comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd


def naive_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the last observed value."""
    return np.full(horizon, train.iloc[-1])


def moving_average_forecast(train: pd.Series, horizon: int, window: int = 7) -> np.ndarray:
    """Forecast using trailing moving average."""
    value = train.tail(window).mean()
    return np.full(horizon, value)


def seasonal_naive_forecast(
    train: pd.Series, dates: pd.DatetimeIndex, horizon: int, season_length: int = 7
) -> np.ndarray:
    """Repeat values from the same weekday in the previous week."""
    forecasts = []
    for i in range(horizon):
        idx = len(train) - season_length + (i % season_length)
        forecasts.append(train.iloc[idx])
    return np.array(forecasts)


def evaluate_forecast(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard forecasting error metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    errors = y_true - y_pred

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    mape = float(np.mean(np.abs(errors / np.maximum(y_true, 1e-6))) * 100)

    return {"mae": mae, "rmse": rmse, "mape": mape}
