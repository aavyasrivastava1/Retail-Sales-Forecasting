"""Facebook Prophet forecasting with custom regressors."""

from __future__ import annotations

import warnings

import pandas as pd
from prophet import Prophet

from src.features.holidays import get_holiday_calendar


def build_prophet_model(
    holidays: pd.DataFrame | None = None,
    use_regressors: bool = True,
) -> Prophet:
    """Configure Prophet with yearly/weekly seasonality and optional regressors."""
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        holidays=holidays,
        changepoint_prior_scale=0.05,
    )

    if use_regressors:
        model.add_regressor("promo_intensity")
        model.add_regressor("is_weekend")
        model.add_regressor("is_holiday")

    return model


def prepare_prophet_data(df: pd.DataFrame) -> pd.DataFrame:
    """Convert feature dataframe to Prophet format (ds, y + regressors)."""
    prophet_df = df.rename(columns={"date": "ds", "sales": "y"}).copy()
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
    return prophet_df


def train_and_predict(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    use_regressors: bool = True,
) -> tuple[pd.DataFrame, Prophet]:
    """Fit Prophet on training data and generate forecasts for future dates."""
    start = train_df["date"].min().strftime("%Y-%m-%d")
    end = future_df["date"].max().strftime("%Y-%m-%d")
    holidays = get_holiday_calendar(start, end)

    model = build_prophet_model(holidays=holidays, use_regressors=use_regressors)

    train_prophet = prepare_prophet_data(train_df)
    future_prophet = prepare_prophet_data(future_df)

    regressor_cols = ["promo_intensity", "is_weekend", "is_holiday"]
    if not use_regressors:
        regressor_cols = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train_prophet)

        forecast = model.predict(future_prophet[["ds"] + regressor_cols])

    return forecast, model
