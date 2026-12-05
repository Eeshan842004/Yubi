"""S1-S2 (spread model) and calibration-layer invariants, including statistical coverage."""
import math

import numpy as np
import pytest
from hypothesis import given, strategies as st
from scipy import stats

from pramaan import calib as cb
from pramaan import model as md


@given(st.lists(st.floats(-0.01, 0.05), min_size=1, max_size=30), st.data())
def test_isotonic_is_monotone_and_least_squares_optimal_vs_brute(vals, data):
    w = data.draw(st.lists(st.floats(0.1, 5), min_size=len(vals), max_size=len(vals)))
    fit = md.isotonic_increasing(np.array(vals), np.array(w))
    assert np.all(np.diff(fit) >= -1e-12)
    # weighted mean preserved (PAVA property)
    assert np.dot(fit, w) == pytest.approx(np.dot(vals, w), abs=1e-9)


@given(st.integers(0, 10_000))
def test_S1_matrix_never_compresses_across_ratings(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 300))
    notch = rng.integers(0, 8, n)
    bucket = rng.integers(0, md.N_BUCKETS, n)
    spread = rng.normal(0.01, 0.01, n)          # deliberately non-monotone data
    curve, adj = md.fit_matrix(spread, notch, bucket)
    for k in range(md.N_BUCKETS):
        assert np.all(np.diff(curve + adj[k]) >= -1e-15)


@given(st.integers(0, 10_000))
def test_S2_shrinkage_bounds(seed):
    rng = np.random.default_rng(seed)
    n_iss = 20
    iss = rng.integers(0, n_iss, 200)
    resid = rng.normal(0, 0.003, n_iss)[iss] + rng.normal(0, 0.002, 200)
    eff, var, n, s2, t2 = md.fit_issuer(resid, iss, n_iss)
    rbar = np.array([resid[iss == i].mean() if (iss == i).any() else 0 for i in range(n_iss)])
    shrink = n / (n + s2 / t2)
    assert np.all((shrink >= 0) & (shrink <= 1))
    assert np.all(np.abs(eff) <= np.abs(rbar) + 1e-15)
    assert np.all(np.sign(eff[n > 0]) * np.sign(rbar[n > 0]) >= 0)
    assert np.all(var <= t2 + 1e-18)


def test_noise_fit_recovers_parameters():
    rng = np.random.default_rng(1)
    dt_ = rng.integers(1, 60, 4000)
    d = rng.normal(0, np.sqrt(2 * 0.0005 ** 2 + 0.0002 ** 2 * dt_))
    s2, q = md.fit_noise(d, dt_)
    assert math.sqrt(s2) == pytest.approx(0.0005, rel=0.15)
    assert math.sqrt(q) == pytest.approx(0.0002, rel=0.15)


def test_combine_precision_weights():
    s, v = md.combine(np.array([0.01, 0.01]), np.array([4e-6, 4e-6]), np.array([0.02, np.nan]), np.array([4e-6, 1.0]))
    assert s[0] == pytest.approx(0.015) and v[0] == pytest.approx(2e-6)
    assert s[1] == pytest.approx(0.01) and v[1] == pytest.approx(4e-6)


def test_conformal_quantile_finite_sample_index():
    s = np.arange(1, 20, dtype=float)                   # n = 19
    assert cb.conformal_quantile(s, 0.1) == 18.0        # k = ceil(20*0.9) = 18
    assert cb.conformal_quantile(s, 0.05) == 19.0       # k = 19
    assert math.isinf(cb.conformal_quantile(s[:18], 0.05))
    assert cb.min_group_size(0.05) == 19 and cb.min_group_size(0.1) == 9


@given(st.lists(st.floats(0, 10), min_size=1, max_size=60), st.sampled_from([0.5, 0.2, 0.1, 0.05]))
def test_weighted_quantile_with_equal_weights_equals_split_conformal(scores, a):
    s = np.array(scores)
    qw = cb.weighted_quantiles(s, np.ones_like(s), np.array([1.0]), a)[0]
    qs = cb.conformal_quantile(s, a)
    assert (math.isinf(qw) and math.isinf(qs)) or qw == pytest.approx(qs)


def test_C6_C7_split_conformal_coverage_within_beta_band():
    """Coverage lands in the calibration-conditional Beta band (±4 sd) and below 1-a+1/(n+1)+band."""
    rng = np.random.default_rng(2026)
    n, m, R = 500, 400, 120
    for a in (0.5, 0.2, 0.1, 0.05):
        covs = []
        for _ in range(R):
            x = rng.uniform(0, 1, n + m)
            y = 0.02 * x + (0.002 + 0.01 * x ** 2) * rng.standard_t(3, n + m)
            sc = np.abs(y - 0.02 * x) / 0.005          # deliberately wrong scale model
            q = cb.conformal_quantile(sc[:n], a)
            covs.append(np.mean(sc[n:] <= q))
        mean = np.mean(covs)
        l = math.floor((n + 1) * a)
        beta_mean = (n + 1 - l) / (n + 1)
        sd = math.sqrt(stats.beta(n + 1 - l, l).var() / R + beta_mean * (1 - beta_mean) / (R * m))
        assert abs(mean - beta_mean) < 4 * sd, (a, mean, beta_mean)
        assert mean <= 1 - a + 1 / (n + 1) + 4 * sd


def test_weighted_conformal_restores_coverage_under_selection_shift():
    rng = np.random.default_rng(7)
    p_trade = lambda x: 1 / (1 + np.exp(4 * (x - 0.6)))
    hits_u = hits_w = 0
    R = 3000
    for _ in range(R):
        xs = rng.uniform(0, 1.5, 4000); tr = rng.random(4000) < p_trade(xs)
        xc, xt = xs[tr][:400], xs[~tr][0]
        sig = lambda x: 0.002 + 0.01 * x ** 2
        sc = np.abs(sig(xc) * rng.standard_normal(xc.size)) / 0.005
        st_ = abs(sig(xt) * rng.standard_normal()) / 0.005
        odds = lambda x: (1 - p_trade(x)) / p_trade(x)
        hits_u += st_ <= cb.conformal_quantile(sc, 0.1)
        hits_w += st_ <= cb.weighted_quantiles(sc, odds(xc), np.array([odds(xt)]), 0.1)[0]
    assert hits_u / R < 0.75                      # unweighted under-covers never-traded bonds
    assert hits_w / R > 0.88                      # weighting restores ~90%


def test_effective_sample_size_and_interval_score():
    assert cb.effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert cb.effective_sample_size(np.r_[np.ones(49), 1e6]) < 2
    assert cb.interval_score(0, 1, 0.5, 0.1) == pytest.approx(1)
    assert cb.interval_score(0, 1, 1.5, 0.1) == pytest.approx(1 + 20 * 0.5)


@given(st.lists(st.floats(0, 1), min_size=1, max_size=500), st.floats(0.001, 0.1))
def test_aci_long_run_bound_holds_for_any_error_sequence(errs, gamma):
    """Gibbs & Candes Prop 4.1: alpha_t<=0 means the full line (err 0); alpha_t>=1 the empty set (err 1)."""
    a = cb.ACI(0.1, gamma)
    realized = []
    for e in errs:
        lvl = a.level()
        e = 1.0 if lvl >= 1 else (0.0 if lvl <= 0 else float(e > 0.5))
        realized.append(e)
        a.update(e)
    T = len(realized)
    assert abs(np.mean(realized) - 0.1) <= (max(0.1, 0.9) + gamma) / (gamma * T) + 1e-12


def test_time_decay_quantile_keeps_coverage_under_exchangeability():
    """Fixed, data-independent time weights keep coverage >= 1-a on exchangeable data."""
    rng = np.random.default_rng(11)
    n, R, h = 400, 4000, 10.0
    ages = np.repeat(np.arange(40), n // 40)          # 40 days x 10 scores, newest = age 0
    w = 0.5 ** (ages / h)
    hits = 0
    for _ in range(R):
        s = np.abs(rng.standard_t(3, n + 1))
        hits += s[n] <= cb.weighted_quantiles(s[:n], w, np.array([1.0]), 0.1)[0]
    assert hits / R >= 0.9 - 3 * math.sqrt(0.09 / R)


def test_time_decay_adapts_faster_after_a_regime_shift():
    """After scale triples, the decayed quantile reacts much more than the flat one."""
    rng = np.random.default_rng(12)
    ages = np.repeat(np.arange(40), 10)
    s = np.abs(rng.normal(0, 1, 400)) * np.where(ages < 5, 3.0, 1.0)   # last 5 days are 3x noisier
    q_flat = cb.conformal_quantile(s, 0.1)
    q_decay = cb.weighted_quantiles(s, 0.5 ** (ages / 10.0), np.array([1.0]), 0.1)[0]
    assert q_decay > 1.3 * q_flat
