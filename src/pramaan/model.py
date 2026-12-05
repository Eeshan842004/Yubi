"""Point model for spreads, mirroring the AMFI valuation waterfall.

spread_hat = matrix[rating, tenor bucket] + shrunk issuer effect, then precision-combined
with the bond's own last trade (market-move adjusted, variance growing with staleness).
All inputs are trades strictly before the valuation day (no look-ahead).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TENOR_EDGES = np.array([1.0, 3.0, 5.0, 7.0])          # buckets: <1, 1-3, 3-5, 5-7, 7+
N_BUCKETS = len(TENOR_EDGES) + 1
N_NOTCH = 8
NOTCH_STEP_PRIOR = 0.0025   # 25 bp per notch: used only to extend the ladder past observed ratings
LIQ_EDGES = (1, 4)          # trades in trailing window: 0 illiquid, 1-3 semi, 4+ liquid
LEVELS = {0: "L1_same_bond", 1: "L2_same_issuer", 2: "L3_matrix"}


def tenor_bucket(tenor) -> np.ndarray:
    return np.searchsorted(TENOR_EDGES, np.asarray(tenor, dtype=float), side="right")


def rating_band(notch) -> np.ndarray:
    """0 = AAA/AA+, 1 = AA/AA-/A+, 2 = A and below."""
    n = np.asarray(notch)
    return np.where(n <= 1, 0, np.where(n <= 4, 1, 2))


def liquidity_class(n_trades) -> np.ndarray:
    n = np.asarray(n_trades)
    return np.where(n >= LIQ_EDGES[1], 2, np.where(n >= LIQ_EDGES[0], 1, 0))


def group_id(notch, n_trades) -> np.ndarray:
    """Mondrian group: rating band x liquidity class (9 groups). Depends on features only."""
    return rating_band(notch) * 3 + liquidity_class(n_trades)


def isotonic_increasing(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: least-squares non-decreasing fit."""
    vals, wts, cnt = [], [], []
    for v, w in zip(np.asarray(values, float), np.asarray(weights, float)):
        vals.append(v); wts.append(w); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w2 = wts[-2] + wts[-1]
            v2 = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w2
            c2 = cnt[-2] + cnt[-1]
            vals[-2:], wts[-2:], cnt[-2:] = [v2], [w2], [c2]
    return np.repeat(vals, cnt)


@dataclass
class Fit:
    notch_curve: np.ndarray      # (N_NOTCH,) non-decreasing
    bucket_adj: np.ndarray       # (N_BUCKETS,)
    issuer_eff: np.ndarray       # (n_issuers,)
    issuer_var: np.ndarray       # (n_issuers,)
    issuer_n: np.ndarray         # (n_issuers,)
    sigma2: float                # within-issuer residual variance
    tau2: float                  # between-issuer variance
    sig_o2: float                # trade observation noise variance
    q: float                     # staleness variance per business day

    @property
    def lam(self) -> float:
        return self.sigma2 / self.tau2

    def matrix(self, notch, bucket) -> np.ndarray:
        return self.notch_curve[np.asarray(notch)] + self.bucket_adj[np.asarray(bucket)]


def fit_matrix(spread, notch, bucket):
    """Tenor-agnostic notch ladder (isotonic in rating) + additive tenor-bucket adjustment.

    Additivity means the AMFI no-compression rule holds at every tenor by construction.
    """
    spread, notch, bucket = map(np.asarray, (spread, notch, bucket))
    med = np.full(N_NOTCH, np.nan)
    cnt = np.zeros(N_NOTCH)
    for k in range(N_NOTCH):
        m = notch == k
        if m.any():
            med[k], cnt[k] = np.median(spread[m]), m.sum()
    obs = np.where(cnt > 0)[0]
    if obs.size == 0:
        raise ValueError("no trades to fit the matrix")
    iso = isotonic_increasing(med[obs], cnt[obs])
    curve = np.interp(np.arange(N_NOTCH), obs, iso)
    # extend beyond observed range with a documented prior step (never compresses)
    lo, hi = obs.min(), obs.max()
    curve[:lo] = iso[0] - NOTCH_STEP_PRIOR * (lo - np.arange(lo))
    curve[hi + 1:] = iso[-1] + NOTCH_STEP_PRIOR * (np.arange(hi + 1, N_NOTCH) - hi)
    curve = np.maximum.accumulate(curve)
    resid = spread - curve[notch]
    adj = np.zeros(N_BUCKETS)
    for k in range(N_BUCKETS):
        m = bucket == k
        if m.any():  # shrink sparse buckets toward 0 (tenor-neutral)
            adj[k] = np.median(resid[m]) * m.sum() / (m.sum() + 10)
    return curve, adj


def fit_issuer(resid, issuer, n_issuers: int):
    """Empirical-Bayes normal-normal shrinkage: u_i = n/(n+lambda) * rbar_i."""
    resid, issuer = np.asarray(resid, float), np.asarray(issuer)
    n = np.bincount(issuer, minlength=n_issuers).astype(float)
    s = np.bincount(issuer, weights=resid, minlength=n_issuers)
    rbar = np.divide(s, n, out=np.zeros(n_issuers), where=n > 0)
    multi = n >= 2
    within = resid - rbar[issuer]
    dof = (n[multi] - 1).sum()
    sigma2 = float((within[multi[issuer]] ** 2).sum() / dof) if dof > 0 else float(np.var(resid) + 1e-8)
    sigma2 = max(sigma2, 1e-8)
    obs = n > 0
    tau2 = float(np.mean(rbar[obs] ** 2 - sigma2 / n[obs])) if obs.any() else 0.0
    tau2 = max(tau2, 0.05 * sigma2, 1e-8)
    shrink = n / (n + sigma2 / tau2)
    eff = shrink * rbar
    var = sigma2 * tau2 / (sigma2 + n * tau2)
    return eff, var, n, sigma2, tau2


def fit_noise(pairs_diff, pairs_dt):
    """Var(d) = 2 sig_o^2 + q * dt from consecutive same-bond trade pairs (OLS, floored)."""
    d2 = np.asarray(pairs_diff, float) ** 2
    dt = np.asarray(pairs_dt, float)
    if d2.size < 10:
        return (0.0006) ** 2, (0.0002) ** 2
    d2 = np.minimum(d2, np.quantile(d2, 0.95))   # robust to residual outliers
    A = np.c_[np.full(dt.size, 2.0), dt]
    coef, *_ = np.linalg.lstsq(A, d2, rcond=None)
    sig_o2 = max(float(coef[0]), (0.0002) ** 2)
    q = max(float(coef[1]), 0.0)
    return sig_o2, q


def combine(s_model, v_model, s_last, v_last):
    """Precision-weighted combination; NaN s_last means no anchor."""
    has = np.isfinite(s_last)
    w_m = 1 / v_model
    w_l = np.where(has, 1 / np.where(has, v_last, 1.0), 0.0)
    s = (s_model * w_m + np.where(has, s_last, 0.0) * w_l) / (w_m + w_l)
    v = 1 / (w_m + w_l)
    return s, v


def fit_features(resid, F, ridge: float = 1.0):
    """Ridge regression of matrix residuals on observable bond features (sector, size, security).

    Mirrors the 'similar issuer' step of the waterfall: it is generic (log size and its square,
    sector and security dummies), not a copy of any generator formula.
    """
    resid, F = np.asarray(resid, float), np.asarray(F, float)
    A = F.T @ F + ridge * np.eye(F.shape[1]) * len(resid) * 1e-3
    return np.linalg.solve(A, F.T @ resid)
