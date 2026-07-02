#!/usr/bin/env python3
"""
Retail Sales Forecasting Pipeline

End-to-end demand forecasting with Facebook Prophet, STL decomposition,
feature engineering, and automated Excel reporting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.decomposition import run_stl_decomposition
from src.data.generate_sample_data import save_sample_data
from src.features.promotions import add_promotional_features
from src.features.seasonal import add_seasonal_features
from src.models.baseline import (
    evaluate_forecast,
    moving_average_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)
from src.models.prophet_model import train_and_predict
from src.reporting.excel_reporter import generate_excel_report


def load_config() -> dict:
    config_path = PROJECT_ROOT / "config" / "settings.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_promotional_features(df)
    df = add_seasonal_features(df)
    return df


def plot_forecast_comparison(
    test_df: pd.DataFrame,
    prophet_forecast: pd.DataFrame,
    baseline_preds: dict[str, list],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(test_df["date"], test_df["sales"], label="Actual", color="#2E86AB", linewidth=2)
    ax.plot(
        prophet_forecast["ds"],
        prophet_forecast["yhat"],
        label="Prophet (with features)",
        color="#A23B72",
        linewidth=2,
    )
    ax.fill_between(
        prophet_forecast["ds"],
        prophet_forecast["yhat_lower"],
        prophet_forecast["yhat_upper"],
        alpha=0.15,
        color="#A23B72",
    )

    colors = {"naive": "#F18F01", "moving_average": "#6B705C", "seasonal_naive": "#C73E1D"}
    for name, preds in baseline_preds.items():
        ax.plot(test_df["date"].values, preds, label=name.replace("_", " ").title(), linestyle="--", color=colors.get(name, "gray"))

    ax.set_title("Retail Sales Forecast: Prophet vs Baseline Models")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Sales (Units)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    config = load_config()
    paths = config["paths"]
    forecast_cfg = config["forecast"]
    data_cfg = config["data"]

    raw_path = PROJECT_ROOT / paths["raw_data"]
    processed_path = PROJECT_ROOT / paths["processed_data"]
    forecasts_dir = PROJECT_ROOT / paths["forecasts_dir"]
    reports_dir = PROJECT_ROOT / paths["reports_dir"]
    figures_dir = PROJECT_ROOT / paths["figures_dir"]

    for d in [raw_path.parent, processed_path.parent, forecasts_dir, reports_dir, figures_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Retail Sales Forecasting Pipeline")
    print("=" * 60)

    # Step 1: Generate / load data
    print("\n[1/6] Generating retail sales data...")
    save_sample_data(
        raw_path,
        start_date=data_cfg["start_date"],
        end_date=data_cfg["end_date"],
        seed=data_cfg["seed"],
    )
    df = pd.read_csv(raw_path, parse_dates=["date"])
    print(f"      Loaded {len(df):,} daily records ({df['date'].min().date()} to {df['date'].max().date()})")

    # Step 2: Feature engineering
    print("\n[2/6] Engineering holiday, promotional, and seasonal features...")
    df = build_features(df)
    df.to_csv(processed_path, index=False)
    print(f"      {df.shape[1]} features created")

    # Step 3: STL decomposition
    print("\n[3/6] Running seasonal-trend decomposition (STL)...")
    run_stl_decomposition(df, period=7, output_path=figures_dir / "stl_decomposition.png")
    print(f"      Saved decomposition plot to {figures_dir / 'stl_decomposition.png'}")

    # Step 4: Train/test split
    horizon = forecast_cfg["train_test_split_days"]
    train_df = df.iloc[:-horizon].copy()
    test_df = df.iloc[-horizon:].copy()
    print(f"\n[4/6] Training on {len(train_df):,} days, evaluating on last {horizon} days")

    # Step 5: Baseline models
    train_sales = train_df["sales"]
    y_true = test_df["sales"].values

    baseline_preds = {
        "naive": naive_forecast(train_sales, horizon),
        "moving_average": moving_average_forecast(train_sales, horizon, window=7),
        "seasonal_naive": seasonal_naive_forecast(
            train_sales, test_df["date"], horizon, season_length=7
        ),
    }

    metrics: dict[str, dict[str, float]] = {}
    for name, preds in baseline_preds.items():
        metrics[name] = evaluate_forecast(y_true, preds)

    # Prophet without extra regressors (simpler baseline)
    print("\n[5/6] Training Prophet models...")
    prophet_simple_forecast, _ = train_and_predict(
        train_df, test_df, use_regressors=False
    )
    metrics["prophet_baseline"] = evaluate_forecast(
        y_true, prophet_simple_forecast["yhat"].values
    )

    # Prophet with holiday, promo, and seasonal regressors
    prophet_forecast, model = train_and_predict(train_df, test_df, use_regressors=True)
    metrics["prophet_with_features"] = evaluate_forecast(
        y_true, prophet_forecast["yhat"].values
    )

    # Step 6: Reporting
    print("\n[6/6] Generating forecasts and Excel reports...")

    best_baseline_mape = min(
        metrics["naive"]["mape"],
        metrics["moving_average"]["mape"],
        metrics["seasonal_naive"]["mape"],
    )
    prophet_mape = metrics["prophet_with_features"]["mape"]
    improvement = (best_baseline_mape - prophet_mape) / best_baseline_mape * 100

    plot_forecast_comparison(
        test_df, prophet_forecast, baseline_preds, figures_dir / "forecast_comparison.png"
    )

    prophet_forecast.to_csv(forecasts_dir / "prophet_forecast.csv", index=False)

    report_path = generate_excel_report(
        sales_df=df,
        forecast_df=prophet_forecast,
        metrics=metrics,
        output_path=reports_dir / "monthly_demand_forecast_report.xlsx",
    )

    # Summary
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)
    print(f"\n  {'Model':<28} {'MAE':>10} {'RMSE':>10} {'MAPE':>10}")
    print("  " + "-" * 58)
    for name, scores in metrics.items():
        label = name.replace("_", " ").title()
        print(f"  {label:<28} {scores['mae']:>10.1f} {scores['rmse']:>10.1f} {scores['mape']:>9.1f}%")

    print(f"\n  Prophet with features reduces MAPE by {improvement:.1f}% vs best traditional baseline")
    print(f"\n  Outputs:")
    print(f"    Forecast plot:  {figures_dir / 'forecast_comparison.png'}")
    print(f"    STL plot:       {figures_dir / 'stl_decomposition.png'}")
    print(f"    Excel report:   {report_path}")
    print(f"    Forecast CSV:   {forecasts_dir / 'prophet_forecast.csv'}")
    print("\n  Pipeline complete.\n")


if __name__ == "__main__":
    main()
