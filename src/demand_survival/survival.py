"""Discrete-time logistic hazard survival model with Harrell's C-index & Kaplan-Meier baseline."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def concordance_index(durations: np.ndarray, events: np.ndarray, risk_scores: np.ndarray) -> float:
    """Compute Harrell's C-index (higher risk_score -> shorter predicted survival)."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    r = np.asarray(risk_scores, dtype=float)

    concordant = permissible = ties = 0.0
    n = len(t)
    for i in range(n):
        if e[i] == 0:
            continue
        # Subject i experienced event at t[i]; compare against all j with t[j] > t[i]
        mask = t > t[i]
        if not np.any(mask):
            continue
        r_j = r[mask]
        permissible += len(r_j)
        concordant += float(np.sum(r[i] > r_j))
        ties += float(np.sum(r[i] == r_j))
    return float((concordant + 0.5 * ties) / max(1.0, permissible))


def kaplan_meier_curve(durations: np.ndarray, events: np.ndarray, time_grid: np.ndarray) -> np.ndarray:
    """Compute non-parametric Kaplan-Meier survival probabilities at each point in time_grid."""
    t = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=int)
    surv = 1.0
    out = np.zeros(len(time_grid), dtype=float)
    prev_t = 0.0
    for idx, tk in enumerate(time_grid):
        # Events occurring in (prev_t, tk]
        event_times = np.sort(np.unique(t[(e == 1) & (t > prev_t) & (t <= tk)]))
        for et in event_times:
            at_risk = float(np.sum(t >= et))
            d = float(np.sum((t == et) & (e == 1)))
            if at_risk > 0:
                surv *= 1.0 - d / at_risk
        out[idx] = surv
        prev_t = float(tk)
    return out


class DiscreteTimeSurvivalModel:
    """Person-period discrete-time hazard model: logit h(t | X) = a_t + X * beta."""

    def __init__(self, bin_edges: tuple[int, ...] = (0, 3, 6, 12, 24, 36, 48, 60, 72)) -> None:
        self.bin_edges = bin_edges
        self.n_bins = len(bin_edges) - 1
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=1000, random_state=42)

    def _expand_person_period(
        self, X: np.ndarray, durations: np.ndarray, events: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        rows_x: list[np.ndarray] = []
        rows_y: list[int] = []
        for i in range(len(X)):
            dur = float(durations[i])
            ev = int(events[i])
            for b in range(self.n_bins):
                lo, hi = self.bin_edges[b], self.bin_edges[b + 1]
                if dur <= lo and b > 0:
                    break
                time_oh = np.zeros(self.n_bins, dtype=float)
                time_oh[b] = 1.0
                rows_x.append(np.concatenate([time_oh, X[i]]))
                in_bin_event = 1 if (ev == 1 and (dur <= hi or b == self.n_bins - 1)) else 0
                rows_y.append(in_bin_event)
                if dur <= hi:
                    break
        return np.vstack(rows_x), np.asarray(rows_y, dtype=int)

    def fit(self, X: np.ndarray, durations: np.ndarray, events: np.ndarray) -> "DiscreteTimeSurvivalModel":
        X_scaled = self.scaler.fit_transform(np.asarray(X, dtype=float))
        X_pp, y_pp = self._expand_person_period(X_scaled, durations, events)
        self.clf.fit(X_pp, y_pp)
        return self

    def predict_survival_curves(self, X: np.ndarray) -> np.ndarray:
        """Return S(t_b | X) of shape (n_samples, n_bins) across bin upper edges."""
        X_scaled = self.scaler.transform(np.asarray(X, dtype=float))
        n = len(X_scaled)
        hazards = np.zeros((n, self.n_bins), dtype=float)
        for b in range(self.n_bins):
            time_oh = np.zeros((n, self.n_bins), dtype=float)
            time_oh[:, b] = 1.0
            X_b = np.hstack([time_oh, X_scaled])
            hazards[:, b] = self.clf.predict_proba(X_b)[:, 1]
        return np.cumprod(1.0 - hazards, axis=1)

    def predict_risk_scores(self, X: np.ndarray) -> np.ndarray:
        """Higher score = higher cumulative churn hazard (1 - mean survival)."""
        curves = self.predict_survival_curves(X)
        return 1.0 - np.mean(curves, axis=1)
