"""Seasonal-trend decomposition using STL."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.seasonal import STL


def run_stl_decomposition(
    df: pd.DataFrame,
    period: int = 7,
    output_path: str | Path | None = None,
) -> STL:
    """
    Decompose retail sales into trend, seasonal, and residual components.

    Uses weekly period (7 days) to capture retail weekly seasonality.
    """
    series = df.set_index("date")["sales"].astype(float)
    stl = STL(series, period=period, robust=True)
    result = stl.fit()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        result.observed.plot(ax=axes[0], title="Observed Sales", color="#2E86AB")
        result.trend.plot(ax=axes[1], title="Trend", color="#A23B72")
        result.seasonal.plot(ax=axes[2], title="Seasonal (Weekly)", color="#F18F01")
        result.resid.plot(ax=axes[3], title="Residual", color="#6B705C")

        for ax in axes:
            ax.set_ylabel("Units")
        axes[-1].set_xlabel("Date")

        plt.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return result
