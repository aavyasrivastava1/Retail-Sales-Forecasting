"""Seasonal feature engineering for retail demand."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_seasonal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode cyclical and calendar seasonal patterns."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])

    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(int)

    out["sin_weekly"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["cos_weekly"] = np.cos(2 * np.pi * out["day_of_week"] / 7)
    out["sin_annual"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25)
    out["cos_annual"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25)

    out["is_q4"] = out["quarter"].eq(4).astype(int)
    out["is_back_to_school"] = out["month"].isin([8, 9]).astype(int)

    return out
