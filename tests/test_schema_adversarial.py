"""Adversarial inputs: bad rows are quarantined with a reason, the run never crashes."""
import datetime as dt

import pandas as pd
import pytest

from pramaan.pipeline import Config, build_market, price_table, run
from pramaan.schema import SchemaError, validate
from pramaan.synth import SynthConfig, generate


@pytest.fixture(scope="module")
def raw():
    d = generate(SynthConfig(seed=5, n_issuers=120, n_days=90, shock_day=None))
    return {k: d[k] for k in ("bonds", "trades", "ratings", "curve")}


def _corrupt(raw):
    r = {k: v.copy() for k, v in raw.items()}
    b0 = r["bonds"].iloc[0]
    bad_bonds = pd.DataFrame([
        {**b0, "isin": "BAD"},                                              # malformed ISIN
        {**b0, "isin": "INE999999901", "coupon": -0.05},                    # negative coupon
        {**b0, "isin": "INE999999902", "maturity": dt.date(2020, 1, 1)},    # maturity before issue
        {**b0, "isin": "INE999999903", "daycount": "WHATEVER"},             # unknown convention
        {**b0, "isin": "INE999999904", "freq": 3},                          # unsupported frequency
        {**b0},                                                             # duplicate ISIN
    ])
    r["bonds"] = pd.concat([r["bonds"], bad_bonds], ignore_index=True)
    t0 = r["trades"].iloc[0]
    bad_tr = pd.DataFrame([
        {**t0, "yield": "abc"}, {**t0, "yield": 0.9}, {**t0, "date": "not-a-date"},
        {**t0, "isin": "INE000000000X"}, {**t0, "size_cr": 0.1},
    ])
    r["trades"] = pd.concat([r["trades"], bad_tr], ignore_index=True)
    r["ratings"] = pd.concat([r["ratings"], pd.DataFrame([{"issuer": "ISS0000", "date": "2026-10-01", "rating": "ZZZ"}])])
    return r


def test_corrupted_rows_quarantined_with_reasons(raw):
    clean, q = validate(_corrupt(raw))
    reasons = set(q["reason"])
    for expected in ("malformed ISIN", "coupon outside [0, 50%]", "maturity not after issue",
                     "unknown day-count convention", "unsupported coupon frequency", "duplicate ISIN",
                     "missing or unparseable field", "yield outside [-5%, 50%]", "unknown ISIN",
                     "below marketable lot (5 cr)", "unknown rating"):
        assert expected in reasons, expected
    mk, q = build_market(clean, q)
    r = run(mk, Config())
    p = price_table(mk, r["valuation"])
    assert len(p) > 0 and p["yield_hat"].notna().all()


def test_missing_column_raises_clear_error(raw):
    r = {k: v.copy() for k, v in raw.items()}
    r["trades"] = r["trades"].drop(columns=["yield"])
    with pytest.raises(SchemaError, match="missing columns"):
        validate(r)


def test_unseen_rating_and_no_comparables_abstain(raw):
    r = {k: v.copy() for k, v in raw.items()}
    # a new issuer rated BBB+ with a single never-traded bond
    b = r["bonds"].iloc[0].copy(); b["isin"] = "INE777777701"; b["issuer"] = "NEWCO"
    r["bonds"] = pd.concat([r["bonds"], pd.DataFrame([b])], ignore_index=True)
    r["ratings"] = pd.concat([r["ratings"], pd.DataFrame([{"issuer": "NEWCO", "date": r["curve"]["date"].iloc[0], "rating": "BBB+"}])])
    clean, q = validate(r)
    mk, q = build_market(clean, q)
    res = run(mk, Config())
    p = price_table(mk, res["valuation"]).set_index("isin")
    row = p.loc["INE777777701"]
    assert row["evidence"] == "L3_matrix" and pd.notna(row["yield_hat"])
    assert row["y_hi_95"] > row["y_lo_95"]


def test_unrated_issuer_abstains(raw):
    r = {k: v.copy() for k, v in raw.items()}
    b = r["bonds"].iloc[0].copy(); b["isin"] = "INE777777702"; b["issuer"] = "NORATING"
    r["bonds"] = pd.concat([r["bonds"], pd.DataFrame([b])], ignore_index=True)
    clean, q = validate(r)
    mk, q = build_market(clean, q)
    res = run(mk, Config())
    p = price_table(mk, res["valuation"]).set_index("isin")
    assert bool(p.loc["INE777777702", "abstain"]) and p.loc["INE777777702", "abstain_reason"] == "no rating"
