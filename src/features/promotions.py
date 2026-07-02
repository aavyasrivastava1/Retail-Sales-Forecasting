"""Promotional feature engineering."""

from __future__ import annotations

import pandas as pd


def add_promotional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling and lagged promotional signals."""
    out = df.copy()
    out = out.sort_values("date").reset_index(drop=True)

    out["promo_7d_avg"] = out["promo_intensity"].rolling(7, min_periods=1).mean()
    out["promo_14d_max"] = out["promo_intensity"].rolling(14, min_periods=1).max()
    out["days_since_promo"] = (
        out.groupby((out["promo_intensity"] > 0).cumsum()).cumcount()
    )
    out.loc[out["promo_intensity"] > 0, "days_since_promo"] = 0

    return out
