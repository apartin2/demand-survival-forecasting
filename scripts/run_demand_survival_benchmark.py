"""End-to-end benchmark on UCI Bike Sharing (731 days) & IBM Telco Churn (7,043 customers)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from demand_survival.capacity import compare_median_vs_newsvendor, critical_fractile
from demand_survival.forecast import (
    QuantileForecastModel,
    build_causal_features,
    rolling_hierarchical_backtest,
)
from demand_survival.survival import (
    DiscreteTimeSurvivalModel,
    concordance_index,
    kaplan_meier_curve,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
BIKE_URL = "https://raw.githubusercontent.com/christophM/interpretable-ml-book/master/data/bike-sharing-daily.csv"
TELCO_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def _ensure_datasets() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in (("bike_sharing_daily.csv", BIKE_URL), ("telco_churn.csv", TELCO_URL)):
        target = RAW_DIR / fname
        if not target.exists():
            urllib.request.urlretrieve(url, target)


def main() -> None:
    _ensure_datasets()
    # 1. Hierarchical Quantile Forecasting on UCI Bike Sharing (731 days)
    bike = pd.read_csv(RAW_DIR / "bike_sharing_daily.csv")
    exog = ["season", "yr", "mnth", "holiday", "weekday", "workingday", "weathersit", "temp", "hum", "windspeed"]
    rolling = rolling_hierarchical_backtest(bike, exog, cutoffs=(400, 480, 560, 640), horizon=30)

    # 2. Asymmetric Newsvendor Capacity Optimization (c_under=$4.00 lost ride vs. c_over=$1.00 idle bike -> q*=0.80)
    q_star = critical_fractile(c_under=4.0, c_over=1.0)
    feat_cas = build_causal_features(bike, "casual", exog)
    feat_reg = build_causal_features(bike, "registered", exog)
    cutoff = 560
    m_cas = QuantileForecastModel("casual", exog, quantiles=(0.50, q_star)).fit(feat_cas.iloc[:cutoff])
    m_reg = QuantileForecastModel("registered", exog, quantiles=(0.50, q_star)).fit(feat_reg.iloc[:cutoff])
    p_cas = m_cas.predict(feat_cas.iloc[cutoff:])
    p_reg = m_reg.predict(feat_reg.iloc[cutoff:])
    cap_cmp = compare_median_vs_newsvendor(
        bike["cnt"].iloc[cutoff:].to_numpy(dtype=float),
        p_cas[0.50] + p_reg[0.50],
        p_cas[q_star] + p_reg[q_star],
        c_under=4.0,
        c_over=1.0,
    )

    # 3. Discrete-Time Survival Analysis on IBM Telco Churn (7,043 customers)
    telco = pd.read_csv(RAW_DIR / "telco_churn.csv")
    telco["TotalCharges"] = pd.to_numeric(telco["TotalCharges"], errors="coerce").fillna(0.0)
    events = (telco["Churn"] == "Yes").astype(int).to_numpy()
    durations = np.maximum(1.0, telco["tenure"].to_numpy(dtype=float))
    X_surv = pd.get_dummies(
        telco[["SeniorCitizen", "Partner", "Dependents", "MonthlyCharges", "Contract", "InternetService", "PaymentMethod"]],
        drop_first=True,
        dtype=float,
    ).to_numpy(dtype=float)

    tr_idx, te_idx = next(StratifiedShuffleSplit(1, test_size=0.30, random_state=42).split(X_surv, events))
    surv_model = DiscreteTimeSurvivalModel().fit(X_surv[tr_idx], durations[tr_idx], events[tr_idx])
    risks = surv_model.predict_risk_scores(X_surv[te_idx])
    curves = surv_model.predict_survival_curves(X_surv[te_idx])
    c_idx = concordance_index(durations[te_idx], events[te_idx], risks)

    km_grid = np.array([3, 6, 12, 24, 36, 48, 60, 72], dtype=float)
    km_te = kaplan_meier_curve(durations[te_idx], events[te_idx], km_grid)
    mean_pred_surv = np.mean(curves, axis=0)

    print(
        json.dumps(
            {
                "bike_hierarchical_rolling": rolling,
                "newsvendor_capacity": cap_cmp.__dict__,
                "telco_survival": {
                    "test_rows": len(te_idx),
                    "event_rate": round(float(np.mean(events[te_idx])), 4),
                    "harrell_c_index": round(c_idx, 4),
                    "months_grid": [int(m) for m in km_grid],
                    "km_observed_survival": [round(float(v), 4) for v in km_te],
                    "model_mean_survival": [round(float(v), 4) for v in mean_pred_surv],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
