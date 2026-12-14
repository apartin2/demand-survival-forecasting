# Demand & Survival Forecasting

Hierarchical quantile forecasting, Cox proportional hazards / time-to-event modeling, and asymmetric capacity optimization.

## Planned Series (3 Parts)
1. **Part 1 (Free):** *Hierarchical Forecasting Without Leakage: Global Models vs. Statistical Baselines* — rolling-origin CV and quantile (pinball) loss.
2. **Part 2 (Paywalled):** *Predicting "When," Not Just "If": Survival & Hazard Modeling in Production* — time-varying covariates and competing-risks evaluation.
## Observed Benchmarks (Real Public Datasets)
- **Hierarchical Quantile Forecasting (`bike_sharing_daily.csv`, 731 days, 4 expanding 30-day PIT folds):**
  - Bottom-up `casual + registered -> cnt` median `RMSE = 904.66` vs. 7-day seasonal naive `RMSE = 1,549.31` (**`41.61%` RMSE reduction**).
  - Raw uncalibrated `[q10, q90]` interval coverage: **`64.2%`** (showing why bottom-up quantile addition + tree models under-cover without conformal calibration).
- **Asymmetric Newsvendor Capacity Optimization (`c_under=$4`, `c_over=$1`, `q*=0.80`):**
  - Cuts realized asymmetric cost by **`44.06%`** (`$245,983.12` vs. `$439,736.82` for median planning).
- **Discrete-Time Survival Analysis (`telco_churn.csv`, 7,043 customers, 2,113 held-out test rows):**
  - **Harrell's C-index = `0.8468`**, closely tracking Kaplan-Meier survival through 36 months (`KM 12m = 0.8475` vs. `Model = 0.8327`).

## Quick start
```bash
python -m pip install -e ".[dev]"
pytest -q
python scripts/run_demand_survival_benchmark.py
```
