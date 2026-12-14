"""Hierarchical quantile forecasting without temporal leakage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_pinball_loss, root_mean_squared_error


def validate_chronological(df: pd.DataFrame, date_col: str) -> None:
    dates = pd.to_datetime(df[date_col])
    if dates.isna().any() or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError(f"PIT violation: '{date_col}' must be strictly increasing and unique")


def build_causal_features(
    df: pd.DataFrame,
    target_col: str,
    exog_cols: list[str],
    date_col: str = "dteday",
) -> pd.DataFrame:
    """Build strictly causal lag/rolling features (shifted by 1 so row t never sees y_t)."""
    validate_chronological(df, date_col)
    out = df[[date_col, target_col] + exog_cols].copy()
    s = out[target_col].astype(float)
    out[f"{target_col}_lag1"] = s.shift(1)
    out[f"{target_col}_lag7"] = s.shift(7)
    out[f"{target_col}_roll7_mean"] = s.shift(1).rolling(7, min_periods=1).mean()
    out[f"{target_col}_roll7_std"] = s.shift(1).rolling(7, min_periods=2).std().fillna(0.0)
    return out


@dataclass
class QuantileForecastModel:
    """Quantile HistGradientBoostingRegressor for q in (0.10, 0.50, 0.90)."""

    target_col: str
    exog_cols: list[str]
    quantiles: tuple[float, ...] = (0.10, 0.50, 0.90)
    random_state: int = 42

    def __post_init__(self) -> None:
        self.models_: dict[float, HistGradientBoostingRegressor] = {}
        self.feature_cols_: list[str] = []

    def fit(self, feat_df: pd.DataFrame) -> "QuantileForecastModel":
        clean = feat_df.dropna().copy()
        self.feature_cols_ = [
            c for c in clean.columns if c not in ("dteday", self.target_col)
        ]
        X = clean[self.feature_cols_].to_numpy(dtype=float)
        y = clean[self.target_col].to_numpy(dtype=float)
        for q in self.quantiles:
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=4,
                max_iter=120,
                random_state=self.random_state,
            )
            m.fit(X, y)
            self.models_[q] = m
        return self

    def predict(self, feat_df: pd.DataFrame) -> dict[float, np.ndarray]:
        X = feat_df[self.feature_cols_].to_numpy(dtype=float)
        raw = {q: np.maximum(0.0, self.models_[q].predict(X)) for q in self.quantiles}
        # Enforce non-crossing quantiles cleanly
        qs = sorted(self.quantiles)
        stacked = np.sort(np.vstack([raw[q] for q in qs]), axis=0)
        return {q: stacked[i] for i, q in enumerate(qs)}


def rolling_hierarchical_backtest(
    df: pd.DataFrame,
    exog_cols: list[str],
    cutoffs: tuple[int, ...] = (400, 480, 560, 640),
    horizon: int = 30,
    date_col: str = "dteday",
) -> dict:
    """Expanding-window PIT backtest reconciling casual + registered -> cnt."""
    validate_chronological(df, date_col)
    feat_cas = build_causal_features(df, "casual", exog_cols, date_col=date_col)
    feat_reg = build_causal_features(df, "registered", exog_cols, date_col=date_col)

    folds: list[dict] = []
    for c in cutoffs:
        if c + horizon > len(df):
            continue
        tr_cas, te_cas = feat_cas.iloc[:c], feat_cas.iloc[c : c + horizon]
        tr_reg, te_reg = feat_reg.iloc[:c], feat_reg.iloc[c : c + horizon]

        m_cas = QuantileForecastModel("casual", exog_cols).fit(tr_cas)
        m_reg = QuantileForecastModel("registered", exog_cols).fit(tr_reg)

        p_cas = m_cas.predict(te_cas)
        p_reg = m_reg.predict(te_reg)

        # Bottom-up reconciliation for median and interval bounds
        y_true = df["cnt"].iloc[c : c + horizon].to_numpy(dtype=float)
        y_q10 = p_cas[0.10] + p_reg[0.10]
        y_q50 = p_cas[0.50] + p_reg[0.50]
        y_q90 = p_cas[0.90] + p_reg[0.90]

        # 7-day seasonal naive baseline (strictly causal: cnt_{t-7})
        y_naive = df["cnt"].shift(7).iloc[c : c + horizon].to_numpy(dtype=float)

        cov80 = float(np.mean((y_true >= y_q10) & (y_true <= y_q90)))
        folds.append(
            {
                "cutoff_day": c,
                "horizon": horizon,
                "model_rmse": round(float(root_mean_squared_error(y_true, y_q50)), 2),
                "model_mae": round(float(mean_absolute_error(y_true, y_q50)), 2),
                "pinball_q50": round(float(mean_pinball_loss(y_true, y_q50, alpha=0.50)), 2),
                "pinball_q90": round(float(mean_pinball_loss(y_true, y_q90, alpha=0.90)), 2),
                "coverage_80": round(cov80, 3),
                "naive7_rmse": round(float(root_mean_squared_error(y_true, y_naive)), 2),
                "naive7_mae": round(float(mean_absolute_error(y_true, y_naive)), 2),
            }
        )

    return {
        "n_folds": len(folds),
        "mean_model_rmse": round(float(np.mean([f["model_rmse"] for f in folds])), 2),
        "mean_naive7_rmse": round(float(np.mean([f["naive7_rmse"] for f in folds])), 2),
        "rmse_reduction_vs_naive_pct": round(
            (np.mean([f["naive7_rmse"] for f in folds]) - np.mean([f["model_rmse"] for f in folds]))
            / max(np.mean([f["naive7_rmse"] for f in folds]), 1e-6)
            * 100.0,
            2,
        ),
        "mean_coverage_80": round(float(np.mean([f["coverage_80"] for f in folds])), 3),
        "folds": folds,
    }
