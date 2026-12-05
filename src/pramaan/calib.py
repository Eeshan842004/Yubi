"""Calibration layer: split conformal, Mondrian groups, weighted conformal, ACI, scoring.

Guarantees (see SUBMISSION.md, Tier A/B/C):
* split conformal with k = ceil((n+1)(1-a)) gives 1-a <= P(cover) <= 1-a+1/(n+1)
  under exchangeability (Lei et al. 2018, Thm 2.2);
* per-group (Mondrian) quantiles give the same guarantee within each pre-declared
  group (Vovk 2012); groups too small for a finite quantile ABSTAIN — they are never
  merged silently (merging cut a small group's coverage to 0.25 in our simulation);
* likelihood-ratio weights with the test point's mass at +inf restore coverage under
  covariate shift (Tibshirani et al. 2019); weights are NOT clipped (clipping cut
  coverage to 0.85 in our simulation); an effective-sample-size floor triggers ABSTAIN;
* ACI keeps long-run miscoverage within (max(a1,1-a1)+g)/(g T) of a (Gibbs & Candes 2021).
"""
from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """k-th smallest score, k = ceil((n+1)(1-alpha)); +inf when k > n."""
    scores = np.asarray(scores, dtype=float)
    n = scores.size
    if not 0 < alpha < 1:
        return math.inf if alpha <= 0 else 0.0
    k = math.ceil((n + 1) * (1 - alpha) - 1e-12)
    if k > n:
        return math.inf
    return float(np.partition(scores, k - 1)[k - 1])


def min_group_size(alpha: float) -> int:
    """Smallest n for which the conformal quantile is finite: n >= 1/alpha - 1."""
    return math.ceil(1 / alpha - 1 - 1e-12)


def weighted_quantiles(scores: np.ndarray, w_cal: np.ndarray, w_test: np.ndarray, alpha: float) -> np.ndarray:
    """Per-test-point weighted conformal quantile with the test weight placed at +inf.

    q(x) = inf{ s : sum_{S_i <= s} w_i / (W + w(x)) >= 1 - alpha }, inf if never reached.
    Vectorised: one sort, then a searchsorted per test point.
    """
    scores = np.asarray(scores, dtype=float)
    w_cal = np.asarray(w_cal, dtype=float)
    w_test = np.atleast_1d(np.asarray(w_test, dtype=float))
    if scores.size == 0:
        return np.full(w_test.shape, math.inf)
    o = np.argsort(scores, kind="stable")
    s, cw = scores[o], np.cumsum(w_cal[o])
    target = (1 - alpha) * (cw[-1] + w_test)
    idx = np.searchsorted(cw, target - 1e-12 * np.maximum(target, 1), side="left")
    out = np.full(w_test.shape, math.inf)
    ok = idx < s.size
    out[ok] = s[idx[ok]]
    return out


def effective_sample_size(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=float)
    s2 = float((w ** 2).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def interval_score(lo, hi, y, alpha: float) -> np.ndarray:
    """Winkler / interval score (Gneiting & Raftery 2007, eq. 43); lower is better."""
    lo, hi, y = map(lambda a: np.asarray(a, dtype=float), (lo, hi, y))
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


class ACI:
    """Adaptive conformal inference: a_{t+1} = a_t + gamma (a - err_t)."""

    def __init__(self, alpha: float, gamma: float = 0.01):
        self.target, self.gamma, self.alpha_t = alpha, gamma, alpha
        self.history: list[float] = []

    def level(self) -> float:
        return self.alpha_t

    def update(self, err_rate: float) -> None:
        self.history.append(err_rate)
        self.alpha_t = self.alpha_t + self.gamma * (self.target - err_rate)


def logistic_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 25) -> np.ndarray:
    """IRLS logistic regression with a small ridge (intercept unpenalised). X includes a 1s column."""
    beta = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0.0
    for _ in range(iters):
        z = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p) + 1e-9
        g = X.T @ (y - p) - pen * beta
        H = (X * W[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def predict_proba(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
