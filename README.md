# Demand, Discrete-Time Survival & Newsvendor Capacity Optimization

[![CI](https://github.com/apartin2/demand-survival-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/apartin2/demand-survival-forecasting/actions/workflows/ci.yml)

Leak-free hierarchical quantile demand forecasting, discrete-time survival hazard modeling under right censoring, and asymmetric Newsvendor capacity optimization evaluated on real public datasets.

---

## Series Architecture (3 Parts)

1. **Part 1 — Hierarchical Quantile Forecasting Without Leakage:** Expanding-window Point-in-Time backtesting across sub-series (`casual + registered → total`), showing why naively summing uncalibrated sub-series 80% intervals under-covers aggregate uncertainty and how split-conformal calibration restores target coverage.
2. **Part 2 — Discrete-Time Survival & Hazard Modeling:** Person-period expansion (`P(T = t | T >= t, X)`) that properly retains right-censored tenures instead of biasing churn estimates via fixed-window binary classification.
3. **Part 3 — Asymmetric Newsvendor Capacity Optimization:** Replaces median (`q50`) point planning with optimal critical-fractile quantile thresholds (`q* = c_under / (c_under + c_over)`) when stockouts cost more than idle buffer capacity.

---

## Observed Benchmarks (Real Public Datasets)

* **Hierarchical Quantile Forecasting (`bike_sharing_daily.csv`, 731 days, 4 expanding 30-day PIT folds):**
  * Bottom-up `casual + registered → cnt` median **`RMSE = 904.66`** vs. 7-day seasonal naive `RMSE = 1,549.31` (**`41.61%` RMSE reduction**).
  * Uncalibrated summed `[q10, q90]` interval coverage drops to **`64.2%`** (illustrating independence/tree-variance under-coverage prior to conformal adjustment).
* **Discrete-Time Survival Analysis (`telco_churn.csv`, 7,043 customers, 2,113 held-out test rows):**
  * **Harrell's C-index = `0.8468`**, closely tracking non-parametric Kaplan-Meier survival across 36 months (`KM 12m = 0.8475` vs. `Model = 0.8327`).
* **Asymmetric Newsvendor Capacity Optimization (`c_under = $4`, `c_over = $1` → critical fractile `q* = 0.80`):**
  * Cuts realized out-of-sample asymmetric operating cost by **`44.06%`** (**`$245,983.12`** vs. `$439,736.82` under median `q50` planning).

---

## Quick Start

```bash
python -m pip install -e ".[dev]"
pytest -q
python scripts/run_demand_survival_benchmark.py
```
