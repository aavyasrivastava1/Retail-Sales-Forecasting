"""Generate synthetic retail sales data with realistic seasonality, holidays, and promotions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _us_retail_holidays(start: str, end: str) -> pd.DataFrame:
    """Major US retail holidays that drive demand spikes."""
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    holidays = []

    for year in years:
        holidays.extend(
            [
                {"ds": f"{year}-01-01", "holiday": "new_year"},
                {"ds": f"{year}-02-14", "holiday": "valentines"},
                {"ds": f"{year}-07-04", "holiday": "independence_day"},
                {"ds": f"{year}-11-{22 + (year * 7) % 7}", "holiday": "thanksgiving"},
                {"ds": f"{year}-11-{29 + (year * 7) % 7}", "holiday": "black_friday"},
                {"ds": f"{year}-12-25", "holiday": "christmas"},
                {"ds": f"{year}-12-31", "holiday": "new_years_eve"},
            ]
        )

    df = pd.DataFrame(holidays)
    df["ds"] = pd.to_datetime(df["ds"])
    return df[df["ds"].between(start, end)]


def _promotional_calendar(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.Series:
    """Simulate promotional events (flash sales, clearance, loyalty weekends)."""
    promo = np.zeros(len(dates), dtype=float)
    promo_types = ["flash_sale", "clearance", "loyalty_weekend", "bundle_deal"]

    for _ in range(24):
        start_idx = rng.integers(0, len(dates) - 7)
        duration = rng.integers(2, 6)
        intensity = rng.uniform(0.08, 0.22)
        promo[start_idx : start_idx + duration] = np.maximum(
            promo[start_idx : start_idx + duration], intensity
        )

    return pd.Series(promo, index=dates, name="promo_intensity")


def generate_retail_sales(
    start_date: str = "2021-01-01",
    end_date: str = "2024-12-31",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create daily retail sales with trend, weekly seasonality, annual seasonality,
  holiday lifts, and promotional uplifts.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)

    t = np.arange(n)
    trend = 1200 + 0.35 * t

    weekly = 180 * np.sin(2 * np.pi * dates.dayofweek / 7)
    annual = 320 * np.sin(2 * np.pi * dates.dayofyear / 365.25 - 0.5)
    weekend_boost = np.where(dates.dayofweek >= 5, 90, 0)

    holidays_df = _us_retail_holidays(start_date, end_date)
    holiday_effect = np.zeros(n)
    holiday_map = {
        "new_year": 0.15,
        "valentines": 0.12,
        "independence_day": 0.10,
        "thanksgiving": 0.08,
        "black_friday": 0.45,
        "christmas": 0.20,
        "new_years_eve": 0.10,
    }
    for _, row in holidays_df.iterrows():
        idx = dates.get_indexer([row["ds"]], method="nearest")[0]
        holiday_effect[idx] = holiday_map.get(row["holiday"], 0.10)

    promo_intensity = _promotional_calendar(dates, rng).values
    promo_uplift = promo_intensity * trend

    noise = rng.normal(0, 45, n)
    sales = trend + weekly + annual + weekend_boost
    sales = sales * (1 + holiday_effect) + promo_uplift + noise
    sales = np.clip(sales, 200, None)

    df = pd.DataFrame(
        {
            "date": dates,
            "sales": sales.round(2),
            "promo_intensity": promo_intensity,
            "is_weekend": (dates.dayofweek >= 5).astype(int),
            "month": dates.month,
            "quarter": dates.quarter,
        }
    )

    holiday_lookup = set(holidays_df["ds"].dt.normalize())
    df["is_holiday"] = df["date"].dt.normalize().isin(holiday_lookup).astype(int)

    return df


def save_sample_data(output_path: str | Path, **kwargs) -> Path:
    """Generate and persist retail sales to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_retail_sales(**kwargs)
    df.to_csv(output_path, index=False)
    return output_path
