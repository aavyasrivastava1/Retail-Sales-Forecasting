"""Holiday calendar features for Prophet and feature engineering."""

from __future__ import annotations

import pandas as pd


def get_holiday_calendar(start: str, end: str) -> pd.DataFrame:
    """Return Prophet-compatible holiday dataframe for US retail events."""
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    rows = []

    for year in years:
        thanksgiving = pd.Timestamp(year=year, month=11, day=1) + pd.DateOffset(
            weeks=3, weekday=3
        )
        black_friday = thanksgiving + pd.Timedelta(days=1)

        rows.extend(
            [
                {"holiday": "new_year", "ds": f"{year}-01-01", "lower_window": -1, "upper_window": 1},
                {"holiday": "valentines", "ds": f"{year}-02-14", "lower_window": -2, "upper_window": 1},
                {"holiday": "independence_day", "ds": f"{year}-07-04", "lower_window": -1, "upper_window": 1},
                {"holiday": "thanksgiving", "ds": thanksgiving.strftime("%Y-%m-%d"), "lower_window": -1, "upper_window": 0},
                {"holiday": "black_friday", "ds": black_friday.strftime("%Y-%m-%d"), "lower_window": 0, "upper_window": 3},
                {"holiday": "christmas", "ds": f"{year}-12-25", "lower_window": -3, "upper_window": 1},
                {"holiday": "new_years_eve", "ds": f"{year}-12-31", "lower_window": -1, "upper_window": 0},
            ]
        )

    holidays = pd.DataFrame(rows)
    holidays["ds"] = pd.to_datetime(holidays["ds"])
    return holidays[holidays["ds"].between(start, end)].reset_index(drop=True)
