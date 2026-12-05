"""Deterministic bond pricing kernel (per 100 face).

Conventions (documented, configurable):
* Accrual and coupon amounts use *scheduled* dates (SEBI CIR/2025/72); payment dates
  are business-day adjusted (following for coupons, preceding for maturity) and are
  reported but do not change accrual.
* Yield basis: annual-compounding XIRR on Act/365 time from settlement, measured to
  scheduled dates — the retail / RFQ display basis in India.
* Price is strictly decreasing and convex in yield for positive cash flows, so the
  yield root is unique; the solver is Newton safeguarded by a bisection bracket.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from .daycount import SEBI_ACT_ACT, add_months, adjust, sebi_denominator, year_fraction

Y_LO, Y_HI = -0.95, 5.0  # solver bracket (decimal yields)


@dataclass(frozen=True)
class Bond:
    isin: str
    issue_date: dt.date
    maturity: dt.date
    coupon: float  # decimal, e.g. 0.0915
    freq: int = 1  # coupons per year: 1, 2, 4, 12
    daycount: str = SEBI_ACT_ACT
    face: float = 100.0

    def __post_init__(self) -> None:
        if self.maturity <= self.issue_date:
            raise ValueError(f"{self.isin}: maturity must be after issue date")
        if self.freq not in (1, 2, 4, 12):
            raise ValueError(f"{self.isin}: unsupported frequency {self.freq}")
        if not (0.0 <= self.coupon < 1.0):
            raise ValueError(f"{self.isin}: coupon must be in [0, 1)")


def schedule(bond: Bond) -> list[dt.date]:
    """Scheduled coupon dates (unadjusted), generated backward from maturity."""
    step = 12 // bond.freq
    dates, k = [], 0
    while True:
        d = add_months(bond.maturity, -step * k)
        if d <= bond.issue_date:
            break
        dates.append(d)
        k += 1
    return dates[::-1]


def _period_start(bond: Bond, sched: list[dt.date], i: int) -> dt.date:
    if i == 0:
        # quasi-coupon start for a short first period: one step before the first coupon,
        # but accrual never starts before the issue date
        return max(bond.issue_date, add_months(sched[0], -12 // bond.freq))
    return sched[i - 1]


def coupon_amount(bond: Bond, start: dt.date, end: dt.date) -> float:
    return bond.face * bond.coupon * year_fraction(start, end, bond.daycount, anchor=end)


def cashflows(bond: Bond, settle: dt.date):
    """Future scheduled dates (> settle), amounts, payment dates and accrued interest."""
    if settle >= bond.maturity:
        raise ValueError(f"{bond.isin}: settlement on/after maturity")
    sched = schedule(bond)
    dates, amts, pays = [], [], []
    accrued = 0.0
    for i, d in enumerate(sched):
        start = _period_start(bond, sched, i)
        if d <= settle:
            continue
        amt = coupon_amount(bond, start, d)
        if not dates:  # current period -> accrued interest (scheduled dates)
            a0 = max(start, bond.issue_date)
            if settle > a0:
                accrued = bond.face * bond.coupon * year_fraction(a0, settle, bond.daycount, anchor=d)
        if d == bond.maturity:
            amt += bond.face
            pays.append(adjust(d, "preceding"))
        else:
            pays.append(adjust(d, "following"))
        dates.append(d)
        amts.append(amt)
    return dates, np.array(amts, dtype=float), pays, accrued


def build_matrix(bonds: list[Bond], settle: dt.date):
    """Padded struct-of-arrays: T (years, Act/365) and C (amounts), shape N x K, plus accrued."""
    rows = [cashflows(b, settle) for b in bonds]
    k = max((len(r[0]) for r in rows), default=1)
    n = len(bonds)
    T = np.zeros((n, k))
    C = np.zeros((n, k))
    acc = np.zeros(n)
    for i, (dates, amts, _, a) in enumerate(rows):
        T[i, : len(dates)] = [(d - settle).days / 365.0 for d in dates]
        C[i, : len(dates)] = amts
        acc[i] = a
    return T, C, acc


def dirty_price(T: np.ndarray, C: np.ndarray, y) -> np.ndarray:
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    return (C * (1.0 + y) ** (-T)).sum(axis=1)


def dprice_dy(T: np.ndarray, C: np.ndarray, y) -> np.ndarray:
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    return (-T * C * (1.0 + y) ** (-T - 1.0)).sum(axis=1)


def ytm(T: np.ndarray, C: np.ndarray, dirty, tol: float = 1e-12, max_iter: int = 100) -> np.ndarray:
    """Vectorised safeguarded Newton. Raises if a target price is outside the bracket."""
    dirty = np.broadcast_to(np.asarray(dirty, dtype=float), (T.shape[0],)).copy()
    lo = np.full(T.shape[0], Y_LO)
    hi = np.full(T.shape[0], Y_HI)
    p_lo, p_hi = dirty_price(T, C, lo), dirty_price(T, C, hi)
    bad = (dirty > p_lo) | (dirty < p_hi) | ~np.isfinite(dirty)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} price(s) outside solvable range [{Y_LO}, {Y_HI}]")
    y = np.clip(np.where(C.sum(axis=1) > 0, 0.08, 0.0), lo, hi)
    for _ in range(max_iter):
        f = dirty_price(T, C, y) - dirty
        # maintain bracket: price decreasing in y
        hi = np.where(f < 0, y, hi)
        lo = np.where(f > 0, y, lo)
        step = f / dprice_dy(T, C, y)
        y_new = y - step
        outside = (y_new <= lo) | (y_new >= hi) | ~np.isfinite(y_new)
        y_new = np.where(outside, 0.5 * (lo + hi), y_new)
        if np.all(np.abs(y_new - y) < tol):
            return y_new
        y = y_new
    return y


def macaulay_duration(T: np.ndarray, C: np.ndarray, y) -> np.ndarray:
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    disc = C * (1.0 + y) ** (-T)
    return (T * disc).sum(axis=1) / disc.sum(axis=1)


def modified_duration(T: np.ndarray, C: np.ndarray, y) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return macaulay_duration(T, C, y) / (1.0 + y)


def price_bond(bond: Bond, settle: dt.date, y: float) -> dict:
    """Convenience scalar pricer used by the CLI and golden tests."""
    T, C, acc = build_matrix([bond], settle)
    dirty = float(dirty_price(T, C, y)[0])
    md = float(modified_duration(T, C, np.array([y]))[0])
    return {"dirty": dirty, "accrued": float(acc[0]), "clean": dirty - float(acc[0]),
            "mod_duration": md, "dv01": md * dirty * 1e-4}


class CashflowBook:
    """Precomputed padded schedules for many bonds; slicing by settlement date is pure NumPy.

    Built once per universe (schedules depend only on static term-sheet data), then
    `matrix(settle)` returns T, C, accrued for any settlement date in O(N*K).
    SEBI_ACT_ACT and ACT_365F bonds are vectorised; other conventions fall back to the
    scalar path (correct, slower) — G-sec style 30E/360 bonds are rare in this universe.
    """

    def __init__(self, bonds: list[Bond]):
        self.bonds = bonds
        n = len(bonds)
        scheds = [schedule(b) for b in bonds]
        k = max((len(s) for s in scheds), default=1)
        self.dates = np.full((n, k), np.iinfo(np.int64).min, dtype=np.int64)
        self.starts = np.zeros((n, k), dtype=np.int64)
        self.amts = np.zeros((n, k))
        self.rate_per_day = np.zeros((n, k))  # face*coupon/denominator for accrual
        self.vector_ok = np.array([b.daycount in (SEBI_ACT_ACT, "ACT_365F") for b in bonds])
        for i, (b, s) in enumerate(zip(bonds, scheds)):
            for j, d in enumerate(s):
                st = _period_start(b, s, j)
                amt = coupon_amount(b, st, d)
                if d == b.maturity:
                    amt += b.face
                self.dates[i, j] = d.toordinal()
                self.starts[i, j] = max(st, b.issue_date).toordinal()
                self.amts[i, j] = amt
                denom = 365.0
                if b.daycount == SEBI_ACT_ACT:
                    denom = float(sebi_denominator(d))
                self.rate_per_day[i, j] = b.face * b.coupon / denom
        self.maturity = np.array([b.maturity.toordinal() for b in bonds], dtype=np.int64)

    def matrix(self, settle: dt.date, idx: np.ndarray | None = None):
        s = settle.toordinal()
        sel = np.arange(len(self.bonds)) if idx is None else np.asarray(idx)
        dates, amts = self.dates[sel], self.amts[sel]
        if np.any(self.maturity[sel] <= s):
            raise ValueError("settlement on/after maturity for some bonds")
        live = dates > s
        T = np.where(live, (dates - s) / 365.0, 0.0)
        C = np.where(live, amts, 0.0)
        first = np.argmax(live, axis=1)
        r = np.arange(len(sel))
        start = self.starts[sel][r, first]
        acc = np.maximum(s - start, 0) * self.rate_per_day[sel][r, first]
        slow = np.where(~self.vector_ok[sel])[0]
        for i in slow:  # exact scalar path for other conventions
            b = self.bonds[sel[i]]
            dts, a, _, ai = cashflows(b, settle)
            T[i] = 0.0
            C[i] = 0.0
            T[i, : len(dts)] = [(d - settle).days / 365.0 for d in dts]
            C[i, : len(dts)] = a
            acc[i] = ai
        return T, C, acc
