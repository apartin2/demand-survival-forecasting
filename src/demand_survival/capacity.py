"""Asymmetric newsvendor capacity optimization from quantile forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class NewsvendorComparison:
    """Compare asymmetric cost of point-median (q=0.50) vs. critical-fractile planning."""

    critical_fractile: float
    under_cost_per_unit: float
    over_cost_per_unit: float
    median_total_cost: float
    optimal_quantile_total_cost: float
    cost_savings_pct: float


def critical_fractile(c_under: float, c_over: float) -> float:
    """Optimal newsvendor quantile q* = c_under / (c_under + c_over)."""
    if c_under <= 0 or c_over <= 0:
        raise ValueError("c_under and c_over must be > 0")
    return float(c_under / (c_under + c_over))


def asymmetric_newsvendor_cost(y_true: np.ndarray, capacity: np.ndarray, c_under: float, c_over: float) -> float:
    """Compute total asymmetric overage/underage cost across periods."""
    y = np.asarray(y_true, dtype=float)
    cap = np.asarray(capacity, dtype=float)
    under = np.maximum(0.0, y - cap)
    over = np.maximum(0.0, cap - y)
    return float(np.sum(c_under * under + c_over * over))


def compare_median_vs_newsvendor(
    y_true: np.ndarray,
    q50_pred: np.ndarray,
    q_opt_pred: np.ndarray,
    c_under: float = 4.0,
    c_over: float = 1.0,
) -> NewsvendorComparison:
    """Evaluate realized asymmetric cost of median planning vs. optimal quantile planning."""
    q_star = critical_fractile(c_under, c_over)
    med_cost = asymmetric_newsvendor_cost(y_true, q50_pred, c_under, c_over)
    opt_cost = asymmetric_newsvendor_cost(y_true, q_opt_pred, c_under, c_over)
    savings = (med_cost - opt_cost) / max(med_cost, 1e-6) * 100.0
    return NewsvendorComparison(
        critical_fractile=round(q_star, 4),
        under_cost_per_unit=c_under,
        over_cost_per_unit=c_over,
        median_total_cost=round(med_cost, 2),
        optimal_quantile_total_cost=round(opt_cost, 2),
        cost_savings_pct=round(savings, 2),
    )
