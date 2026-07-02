"""Excel report generation for demand forecasts and business performance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _monthly_summary(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    work = df.assign(month=pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp())
    monthly = work.groupby("month", as_index=False).agg(
        total=(value_col, "sum"),
        avg_daily=(value_col, "mean"),
        days=("date", "count"),
    )
    monthly["mom_change_pct"] = monthly["total"].pct_change() * 100
    return monthly


def _performance_kpis(actual: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    forecast_cols = forecast.copy()
    if "ds" in forecast_cols.columns:
        forecast_cols = forecast_cols.rename(columns={"ds": "date", "yhat": "forecast"})
    merged = actual.merge(
        forecast_cols[["date", "forecast"]],
        on="date",
        how="inner",
    )
    errors = merged["sales"] - merged["forecast"]
    mape = (errors.abs() / merged["sales"].clip(lower=1)).mean() * 100

    kpis = pd.DataFrame(
        [
            {"metric": "Total Actual Sales", "value": merged["sales"].sum()},
            {"metric": "Total Forecast Sales", "value": merged["forecast"].sum()},
            {"metric": "Mean Absolute Error", "value": errors.abs().mean()},
            {"metric": "MAPE (%)", "value": mape},
            {"metric": "Forecast Bias", "value": errors.mean()},
        ]
    )
    return kpis


def generate_excel_report(
    sales_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    metrics: dict[str, dict[str, float]],
    output_path: str | Path,
) -> Path:
    """
    Build a multi-sheet Excel workbook with monthly forecasts,
    model comparison, and business performance KPIs.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    forecast_out = forecast_df[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    forecast_out.columns = ["date", "forecast", "lower_bound", "upper_bound"]
    forecast_out["date"] = pd.to_datetime(forecast_out["date"])

    monthly_actual = _monthly_summary(sales_df, "sales")
    monthly_forecast = _monthly_summary(forecast_out, "forecast")
    monthly_combined = monthly_actual.merge(
        monthly_forecast[["month", "total", "avg_daily"]],
        on="month",
        how="outer",
        suffixes=("_actual", "_forecast"),
    )

    metrics_df = pd.DataFrame(
        [
            {"model": name, **scores}
            for name, scores in metrics.items()
        ]
    )

    kpis = _performance_kpis(sales_df, forecast_out)

    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        forecast_out.to_excel(writer, sheet_name="Daily Forecast", index=False)
        monthly_combined.to_excel(writer, sheet_name="Monthly Demand", index=False)
        metrics_df.to_excel(writer, sheet_name="Model Comparison", index=False)
        kpis.to_excel(writer, sheet_name="Performance KPIs", index=False)

        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#2E86AB", "font_color": "white"})
        num_fmt = workbook.add_format({"num_format": "#,##0.00"})

        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            worksheet.set_column(0, 10, 16)
            worksheet.set_row(0, None, header_fmt)

        ws_forecast = writer.sheets["Daily Forecast"]
        ws_forecast.set_column("B:D", 14, num_fmt)

    return output_path
