"""C1-C5, S3, D1-D3: end-to-end invariants on a small seeded market."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from pramaan.pipeline import Config, build_market, price_table, run
from pramaan.schema import validate
from pramaan.synth import SynthConfig, generate

SMALL = SynthConfig(seed=101, n_issuers=150, n_days=110, shock_day=None)  # shocks: covered by full runs
TABLES = ("bonds", "trades", "ratings", "curve")


@pytest.fixture(scope="module")
def world():
    d = generate(SMALL)
    raw = {k: d[k] for k in TABLES}
    clean, q = validate(raw)
    mk, q = build_market(clean, q)
    r = run(mk, Config(), truth=d["truth"])
    return dict(d=d, raw=raw, mk=mk, r=r, prices=price_table(mk, r["valuation"]))


def _prices(raw, cfg=Config()):
    clean, q = validate({k: v.copy() for k, v in raw.items()})
    mk, q = build_market(clean, q)
    r = run(mk, cfg)
    return price_table(mk, r["valuation"]), r


def test_C1_intervals_nested_and_contain_point(world):
    p = world["prices"]
    pcts = [50, 80, 90, 95]
    for a, b in zip(pcts[:-1], pcts[1:]):
        assert (p[f"y_lo_{b}"] <= p[f"y_lo_{a}"] + 1e-15).all() and (p[f"y_hi_{b}"] >= p[f"y_hi_{a}"] - 1e-15).all()
        assert (p[f"clean_lo_{b}"] <= p[f"clean_lo_{a}"] + 1e-12).all()
    assert ((p["y_lo_50"] <= p["yield_hat"]) & (p["yield_hat"] <= p["y_hi_50"])).all()


def test_C2_no_nan_every_output_finite_or_flagged(world):
    p = world["prices"]
    num = p.select_dtypes("number")
    assert np.isfinite(num.to_numpy()).all()
    assert set(p.loc[p["abstain"], "abstain_reason"]) <= {"group too small", "degenerate selection weights",
                                                          "weighted quantile infinite", "no rating"}
    assert (p.loc[~p["abstain"], "abstain_reason"] == "").all()


def test_C3_width_never_shrinks_with_staleness():
    """Metamorphic: a staler anchor has a larger anchor variance, so sigma never decreases."""
    from pramaan.model import combine
    sm, vm, sl = np.full(5, 0.01), np.full(5, 4e-6), np.full(5, 0.012)
    ages = np.array([0, 1, 5, 20, 200])
    _, v = combine(sm, vm, sl, 1e-7 + 4e-8 * ages)
    assert np.all(np.diff(v) >= 0)


def test_C4_price_interval_is_monotone_image_of_yield_interval(world):
    p = world["prices"]
    for pct in (50, 80, 90, 95):
        assert (p[f"clean_lo_{pct}"] <= p["clean"] + 1e-9).all() and (p["clean"] <= p[f"clean_hi_{pct}"] + 1e-9).all()


def test_C5_weighting_only_widens(world):
    res = world["r"]["valuation"]["res"]
    for a in (0.5, 0.2, 0.1, 0.05):
        r = res[(a, "fixed")]
        assert np.all(r["q"] >= r["q_u"] - 1e-15)


def test_C6_held_out_coverage_close_to_nominal(world):
    ev = world["r"]["eval"]
    for a in (0.2, 0.1, 0.05):
        cov = ev[f"cov_{a}"].mean()
        assert abs(cov - (1 - a)) < 0.05, (a, cov)
    # conformal beats the same model with Gaussian intervals at 95%
    assert ev["cov_0.05"].mean() > ev["cov_b3_0.05"].mean()


def test_S3_no_lookahead_future_trades_cannot_change_past_predictions(world):
    raw = {k: v.copy() for k, v in world["raw"].items()}
    _, base = _prices(raw)
    cut = sorted(raw["trades"]["date"].unique())[80]
    tr = raw["trades"]
    tr.loc[tr["date"] >= cut, "yield"] += 0.02          # rewrite the future
    _, alt = _prices(raw)
    a = base["trades"]; b = alt["trades"]
    past = a["date"] < cut
    np.testing.assert_array_equal(a.loc[past, "yhat"].to_numpy(), b.loc[past, "yhat"].to_numpy())
    np.testing.assert_array_equal(a.loc[past, "outlier"].to_numpy(), b.loc[past, "outlier"].to_numpy())


def test_D1_determinism_byte_identical(world):
    p1, _ = _prices(world["raw"]); p2, _ = _prices(world["raw"])
    h = lambda p: hashlib.sha256(p.to_csv(index=False, float_format="%.12g").encode()).hexdigest()
    assert h(p1) == h(p2)


def test_D2_input_row_order_invariance(world):
    raw = {k: v.sample(frac=1.0, random_state=3).reset_index(drop=True) for k, v in world["raw"].items()}
    p1, _ = _prices(world["raw"]); p2, _ = _prices(raw)
    pd.testing.assert_frame_equal(p1.sort_values("isin").reset_index(drop=True),
                                  p2.sort_values("isin").reset_index(drop=True), check_exact=False, rtol=1e-12)


def test_D3_translation_equivariance(world):
    """Shift every trade yield by +25bp: point estimates shift by +25bp, widths unchanged."""
    raw = {k: v.copy() for k, v in world["raw"].items()}
    raw["trades"]["yield"] += 0.0025
    p0, _ = _prices(world["raw"]); p1, _ = _prices(raw)
    np.testing.assert_allclose((p1["yield_hat"] - p0["yield_hat"]).to_numpy(), 0.0025, atol=1e-9)
    np.testing.assert_allclose((p1["y_hi_90"] - p1["y_lo_90"]).to_numpy(), (p0["y_hi_90"] - p0["y_lo_90"]).to_numpy(), atol=1e-9)


def test_fat_finger_trades_screened_as_outliers(world):
    tr = world["r"]["trades"]
    truth = world["d"]["truth"][["date", "isin", "true_yield"]]
    m = tr.merge(truth, on=["date", "isin"])
    fat = (m["yield"] - m["true_yield"]).abs() > 0.05
    assert fat.sum() >= 1
    assert m.loc[fat, "outlier"].mean() > 0.9


def test_never_traded_bonds_get_prices_and_intervals(world):
    p = world["prices"]
    traded = set(world["r"]["trades"]["isin"])
    never = p[~p["isin"].isin(traded)]
    assert len(never) > 0
    assert never["yield_hat"].notna().all() and (never["y_hi_90"] > never["y_lo_90"]).all()
