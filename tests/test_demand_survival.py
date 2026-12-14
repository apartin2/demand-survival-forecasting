"""Unit and PIT-leakage tests for forecasting, survival, and newsvendor capacity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from demand_survival.capacity import compare_median_vs_newsvendor, critical_fractile
from demand_survival.forecast import QuantileForecastModel, build_causal_features
from demand_survival.survival import DiscreteTimeSurvivalModel, concordance_index


def test_causal_features_future_perturbation_invariance():
    n = 40
    df = pd.DataFrame(
        {
            "dteday": pd.date_range("2024-01-01", periods=n, freq="D"),
            "cnt": np.arange(100, 100 + n, dtype=float),
            "temp": np.linspace(0.2, 0.8, n),
        }
    )
    f1 = build_causal_features(df, "cnt", ["temp"])

    df_pert = df.copy()
    df_pert.loc[25:, "cnt"] *= 10.0
    df_pert.loc[25:, "temp"] = 0.99
    f2 = build_causal_features(df_pert, "cnt", ["temp"])

    assert f1.iloc[:25].equals(f2.iloc[:25])


def test_quantile_non_crossing_and_newsvendor_fractile():
    assert abs(critical_fractile(4.0, 1.0) - 0.80) < 1e-6

    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "dteday": pd.date_range("2024-01-01", periods=n, freq="D"),
            "cnt": 200.0 + rng.normal(0, 35.0, n),
            "temp": rng.uniform(0, 1, n),
        }
    )
    feat = build_causal_features(df, "cnt", ["temp"])
    m = QuantileForecastModel("cnt", ["temp"], quantiles=(0.10, 0.50, 0.80)).fit(feat.iloc[:90])
    preds = m.predict(feat.iloc[90:])
    assert np.all(preds[0.10] <= preds[0.50])
    assert np.all(preds[0.50] <= preds[0.80])

    cmp = compare_median_vs_newsvendor(
        df["cnt"].iloc[90:].to_numpy(),
        preds[0.50],
        preds[0.80],
        c_under=4.0,
        c_over=1.0,
    )
    assert cmp.optimal_quantile_total_cost <= cmp.median_total_cost


def test_discrete_time_survival_monotone_and_discriminative():
    rng = np.random.default_rng(7)
    n = 400
    x = rng.normal(0, 1, (n, 2))
    rate = np.exp(-2.8 + 1.1 * x[:, 0])
    dur = np.clip(np.ceil(rng.exponential(1.0 / rate)), 1, 72)
    ev = (dur < 60).astype(int)

    model = DiscreteTimeSurvivalModel().fit(x[:280], dur[:280], ev[:280])
    curves = model.predict_survival_curves(x[280:])
    assert np.all((curves >= 0.0) & (curves <= 1.0))
    assert np.all(np.diff(curves, axis=1) <= 1e-9)
    c_idx = concordance_index(dur[280:], ev[280:], model.predict_risk_scores(x[280:]))
    assert c_idx > 0.65
