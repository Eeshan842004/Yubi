"""Seeded synthetic Indian corporate-bond market with a hidden ground truth.

The generator deliberately contains structure the pricing model does NOT have
(nonlinear liquidity premium, issuer jump events, sector shocks, t(3) noise, hidden
distress that both widens spreads and suppresses trading) so that evaluation is not
circular. All randomness flows from one SeedSequence, spawned per component.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .curve import NSS, riskfree_yield
from .daycount import add_months
from .kernel import Bond, CashflowBook, dirty_price

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+"]
BASE_SPREAD = np.array([45, 65, 85, 110, 140, 180, 230, 320]) / 1e4
SECTORS = ["PSU_FI", "NBFC_HFC", "CORPORATE", "INFRA"]
# CCIL NSS parameters published for 3 Dec 2026 (percent). Re-check on ccilindia.com.
CCIL_BASE = dict(b0=7.2138, b1=-1.696, b2=4.8078, b3=2.8208, t1=20.0, t2=2.1488)


@dataclass
class SynthConfig:
    seed: int = 7
    n_issuers: int = 350
    n_days: int = 160
    end_date: dt.date = dt.date(2026, 12, 3)
    shock_day: int | None = 125     # index of +spread regime shock (None = off)
    shock_bp: float = 150.0
    hidden_distress: float = 0.0    # MNAR strength: 0 = selection on observables only
    noise_bp: float = 6.0
    dirty_rows: bool = True         # inject fat-finger / small / duplicate trades
    liquidity: float = 0.0          # trade-intensity offset in logit units (thin market: -1.5)


def business_days(end: dt.date, n: int) -> list[dt.date]:
    days, d = [], end
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= dt.timedelta(days=1)
    return days[::-1]


def generate(cfg: SynthConfig = SynthConfig()) -> dict[str, pd.DataFrame]:
    ss = np.random.SeedSequence(cfg.seed)
    r_iss, r_bond, r_path, r_trade, r_noise = (np.random.default_rng(s) for s in ss.spawn(5))
    days = business_days(cfg.end_date, cfg.n_days)
    D = len(days)

    # ---- issuers -------------------------------------------------------------
    I = cfg.n_issuers
    notch0 = r_iss.choice(len(RATINGS), size=I, p=[.28, .17, .17, .12, .10, .08, .05, .03])
    sector = r_iss.integers(0, len(SECTORS), I)
    issuer_fx = r_iss.normal(0, 1, I) * 0.0020 * (1 + notch0 / 4)
    distress = r_iss.normal(0, 1, I)
    names = [f"ISS{i:04d}" for i in range(I)]

    # rating migrations (monthly-ish hazard), 60% downgrades
    notch = np.zeros((D, I), dtype=int)
    notch[0] = notch0
    for t in range(1, D):
        move = r_path.random(I) < 0.0015
        sign = np.where(r_path.random(I) < 0.6, 1, -1)
        notch[t] = np.clip(notch[t - 1] + move * sign, 0, len(RATINGS) - 1)

    # ---- bonds ---------------------------------------------------------------
    nb = 1 + r_bond.poisson(2.6, I)
    iss_of = np.repeat(np.arange(I), nb)
    B = len(iss_of)
    start = days[0]
    bonds, rows = [], []
    for j in range(B):
        age_m = int(r_bond.integers(1, 48))
        tenor_m = int(r_bond.choice([24, 36, 36, 60, 60, 84, 120]))
        issue = add_months(start, -age_m) + dt.timedelta(days=int(r_bond.integers(0, 25)))
        mat = add_months(issue, tenor_m)
        if mat <= cfg.end_date + dt.timedelta(days=120):
            mat = add_months(cfg.end_date, int(r_bond.integers(5, 60)))
        freq = int(r_bond.choice([1, 1, 1, 2, 4, 12], p=[.5, .15, .1, .1, .1, .05]))
        i = iss_of[j]
        cpn = round(0.068 + BASE_SPREAD[notch0[i]] + r_bond.normal(0, 0.002), 4)
        size = float(np.round(np.exp(r_bond.normal(np.log(250), 0.9)), 1))
        isin = f"INE{i:04d}{j:05d}"
        bonds.append(Bond(isin, issue, mat, cpn, freq))
        rows.append(dict(isin=isin, issuer=names[i], sector=SECTORS[sector[i]], issue_date=issue,
                         maturity=mat, coupon=cpn, freq=freq, daycount="SEBI_ACT_ACT",
                         issue_size_cr=size, secured=bool(r_bond.random() < 0.6)))
    bonds_df = pd.DataFrame(rows)
    size = bonds_df.issue_size_cr.to_numpy()
    book = CashflowBook(bonds)

    # ---- latent spread paths ---------------------------------------------------
    liq_prem = 0.0060 / (1.0 + size / 150.0)                  # nonlinear in size
    bond_fx = r_bond.normal(0, 0.0008, B)
    sector_path = np.cumsum(r_path.normal(0, 0.0003, (D, len(SECTORS))), axis=0)
    issuer_rw = np.cumsum(r_path.normal(0, 0.0001, (D, I)), axis=0)
    jumps = np.cumsum((r_path.random((D, I)) < 0.0004) * r_path.uniform(0.005, 0.015, (D, I)), axis=0)
    curves, truth, trades = [], [], []
    b0, b1 = CCIL_BASE["b0"], CCIL_BASE["b1"]
    mat_ord = np.array([b.maturity.toordinal() for b in bonds])
    issue_ord = np.array([b.issue_date.toordinal() for b in bonds])
    for t, d in enumerate(days):
        b0 += r_path.normal(0, 0.012)
        b1 += r_path.normal(0, 0.015)
        curve = NSS(b0, b1, CCIL_BASE["b2"], CCIL_BASE["b3"], CCIL_BASE["t1"], CCIL_BASE["t2"])
        curves.append(dict(date=d, b0=b0, b1=b1, b2=curve.b2, b3=curve.b3, t1=curve.t1, t2=curve.t2))
        T, C, acc = book.matrix(d)
        rf = riskfree_yield(curve, T, C)
        tenor = (mat_ord - d.toordinal()) / 365.0
        n_t = notch[t, iss_of]
        shock = 0.0
        post = cfg.shock_day is not None and t >= cfg.shock_day
        if post:
            shock = cfg.shock_bp / 1e4 * (0.6 + 0.15 * n_t)
        spread = (BASE_SPREAD[n_t] * (0.85 + 0.035 * tenor) + liq_prem + bond_fx
                  + issuer_fx[iss_of] + issuer_rw[t, iss_of] + jumps[t, iss_of]
                  + sector_path[t, sector[iss_of]] + shock
                  + cfg.hidden_distress * 0.01 * np.maximum(distress[iss_of], 0))
        y_true = rf + spread
        scale_cf = cfg.noise_bp / 1e4 * (3.0 if post else 1.0)
        cf = y_true + scale_cf * r_noise.standard_t(3, B)     # counterfactual "would-be trade"
        truth.append(pd.DataFrame(dict(date=d, isin=bonds_df["isin"].to_numpy(), true_yield=y_true,
                                       cf_trade_yield=cf, rf_yield=rf)))
        # trading: big, recent, high-rated issues trade more; hidden distress suppresses trading
        age = (d.toordinal() - issue_ord) / 365.0
        logit = (-3.0 + cfg.liquidity + 0.85 * (np.log(size) - np.log(250)) - 0.22 * n_t - 0.20 * age
                 - cfg.hidden_distress * 1.5 * distress[iss_of])
        p = 1 / (1 + np.exp(-logit))
        hit = np.where(r_trade.random(B) < p)[0]
        if len(hit):
            scale = cfg.noise_bp / 1e4 * (3.0 if post else 1.0)
            y_obs = y_true[hit] + scale * r_noise.standard_t(3, len(hit))
            dirty = dirty_price(T[hit], C[hit], y_obs)
            clean = dirty - acc[hit]
            tsize = np.round(np.exp(r_noise.normal(np.log(20), 0.8, len(hit))) + 5, 1)
            trades.append(pd.DataFrame(dict(date=d, isin=bonds_df["isin"].to_numpy()[hit],
                                            yield_=y_obs, clean_price=clean, size_cr=tsize)))
    trades_df = pd.concat(trades, ignore_index=True).rename(columns={"yield_": "yield"})
    if cfg.dirty_rows:
        trades_df = _inject_dirty_rows(trades_df, r_noise)
    ratings = []
    for i in range(I):
        ratings.append(dict(issuer=names[i], date=days[0], rating=RATINGS[notch[0, i]]))
        ch = np.where(np.diff(notch[:, i]) != 0)[0] + 1
        for t in ch:
            ratings.append(dict(issuer=names[i], date=days[t], rating=RATINGS[notch[t, i]]))
    return dict(bonds=bonds_df, trades=trades_df.sort_values(["date", "isin"], kind="stable").reset_index(drop=True),
                ratings=pd.DataFrame(ratings), curve=pd.DataFrame(curves),
                truth=pd.concat(truth, ignore_index=True))


def _inject_dirty_rows(tr: pd.DataFrame, rng) -> pd.DataFrame:
    """Realistic data-quality problems the screens must catch."""
    n = max(3, len(tr) // 400)
    fat = tr.sample(n, random_state=int(rng.integers(1 << 31))).copy()
    fat["yield"] = fat["yield"] + 0.10                          # 1,000 bp fat-finger
    small = tr.sample(n, random_state=int(rng.integers(1 << 31))).copy()
    small["size_cr"] = 0.5                                      # below marketable lot
    dup = tr.sample(n, random_state=int(rng.integers(1 << 31))).copy()  # exact duplicates
    bad = tr.sample(2, random_state=int(rng.integers(1 << 31))).copy()
    bad["isin"] = "NOT_AN_ISIN"                                 # unknown instrument
    return pd.concat([tr, fat, small, dup, bad], ignore_index=True)


def write(data: dict[str, pd.DataFrame], out_dir) -> None:
    import pathlib
    out = pathlib.Path(out_dir)
    (out / "_truth").mkdir(parents=True, exist_ok=True)
    data["bonds"].to_csv(out / "bonds.csv", index=False)
    data["trades"].to_csv(out / "trades.csv", index=False, float_format="%.8f")
    data["ratings"].to_csv(out / "ratings.csv", index=False)
    data["curve"].to_csv(out / "curve.csv", index=False, float_format="%.6f")
    data["truth"][["date", "isin", "true_yield", "cf_trade_yield"]].to_csv(
        out / "_truth" / "truth.csv.gz", index=False, float_format="%.7f",
        compression={"method": "gzip", "mtime": 0})
