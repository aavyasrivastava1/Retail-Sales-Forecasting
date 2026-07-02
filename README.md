# Retail Sales Forecasting

A time-series forecasting pipeline for retail demand planning and inventory optimization. Built with **Facebook Prophet**, **Pandas**, and **STL seasonal-trend decomposition**, with automated **Excel reporting** for monthly demand forecasts and business performance KPIs.

## Highlights

- **Prophet forecasting** with custom holiday, promotional, and seasonal regressors
- **STL decomposition** to separate trend, weekly seasonality, and residuals
- **Baseline comparison** (naive, moving average, seasonal naive) to quantify model lift
- **Excel automation** — multi-sheet workbooks with daily forecasts, monthly demand, model metrics, and KPIs
- **One-command setup** — auto-creates and activates a Python virtual environment

## Project Structure

```
Retail-Sales-Forecasting/
├── config/settings.yaml       # Pipeline configuration
├── data/
│   ├── raw/                   # Generated retail sales CSV
│   └── processed/             # Feature-engineered dataset
├── outputs/
│   ├── forecasts/             # Prophet forecast CSV
│   ├── reports/               # Excel business reports
│   └── figures/               # STL & forecast plots
├── src/
│   ├── data/                  # Synthetic data generation
│   ├── features/              # Holiday, promo, seasonal features
│   ├── models/                # Prophet & baseline models
│   ├── analysis/              # STL decomposition
│   └── reporting/             # Excel report builder
├── run.py                     # Main pipeline entry point
├── run.sh                     # Auto-venv launcher
├── setup.sh                   # Environment setup
└── requirements.txt
```

## Quick Start

### Option 1: One-command run (recommended)

```bash
chmod +x setup.sh run.sh
./run.sh
```

`run.sh` automatically creates `.venv`, installs dependencies on first run, and executes the full pipeline.

### Option 2: Manual setup

```bash
./setup.sh
source .venv/bin/activate
python run.py
```

### Option 3: Make

```bash
make setup   # first time only
make run
```

## Pipeline Steps

1. **Data generation** — synthetic daily retail sales with trend, weekly/annual seasonality, US retail holidays, and promotional events
2. **Feature engineering** — holiday flags, promotional rolling features, cyclical seasonal encodings
3. **STL decomposition** — weekly seasonal-trend decomposition plot
4. **Model training** — Prophet with and without custom regressors; baseline models for comparison
5. **Evaluation** — MAE, RMSE, MAPE on held-out test period
6. **Reporting** — Excel workbook and forecast visualization

## Outputs

| File | Description |
|------|-------------|
| `outputs/reports/monthly_demand_forecast_report.xlsx` | Multi-sheet Excel report |
| `outputs/figures/forecast_comparison.png` | Prophet vs baseline forecast chart |
| `outputs/figures/stl_decomposition.png` | Trend / seasonal / residual decomposition |
| `outputs/forecasts/prophet_forecast.csv` | Daily forecast with confidence intervals |

### Excel Report Sheets

- **Daily Forecast** — date, forecast, lower/upper bounds
- **Monthly Demand** — aggregated actual vs forecast with month-over-month change
- **Model Comparison** — MAE, RMSE, MAPE across all models
- **Performance KPIs** — total sales, forecast bias, accuracy metrics

## Configuration

Edit `config/settings.yaml` to adjust date ranges, forecast horizon, and output paths:

```yaml
data:
  start_date: "2021-01-01"
  end_date: "2024-12-31"

forecast:
  horizon_days: 90
  train_test_split_days: 90
```

## Tech Stack

| Tool | Purpose |
|------|---------|
| Facebook Prophet | Time-series forecasting with holidays & regressors |
| statsmodels (STL) | Seasonal-trend decomposition |
| Pandas | Data manipulation & Excel I/O |
| xlsxwriter | Formatted Excel report generation |
| Matplotlib | Forecast & decomposition visualizations |

## Requirements

- Python 3.9+
- macOS / Linux / WSL (tested on macOS)

## License

MIT
