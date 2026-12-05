"""Day-count conventions and business-day rules (integer day arithmetic only).

SEBI_ACT_ACT follows SEBI CIR/IMD/DF-1/122/2016 (carried into Master Circular
SEBI/HO/DDHS/PoD1/P/CIR/2024/54): interest = actual days in the period divided by
365, or by 366 when the one-year period ending on the coupon date contains 29 Feb.
Interpretation note: the "one-year period" is anchored on the coupon (period end)
date; this is documented in README and tested in tests/test_kernel.py (K4).
"""
from __future__ import annotations

import datetime as dt

SEBI_ACT_ACT = "SEBI_ACT_ACT"
THIRTY_E_360 = "30E_360"
ACT_365F = "ACT_365F"
CONVENTIONS = (SEBI_ACT_ACT, THIRTY_E_360, ACT_365F)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def add_months(d: dt.date, months: int) -> dt.date:
    """Shift by whole months, clamping to month end (31 Jan + 1M = 28/29 Feb)."""
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    last = [31, 29 if is_leap(y) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    return dt.date(y, m, min(d.day, last))


def contains_feb29(start: dt.date, end: dt.date) -> bool:
    """True if a 29 February lies in the half-open interval (start, end]."""
    for y in range(start.year, end.year + 1):
        if is_leap(y):
            f = dt.date(y, 2, 29)
            if start < f <= end:
                return True
    return False


def sebi_denominator(anchor: dt.date) -> int:
    """366 if the one-year period ending on `anchor` contains 29 Feb, else 365."""
    one_year_before = add_months(anchor, -12)
    return 366 if contains_feb29(one_year_before, anchor) else 365


def year_fraction(start: dt.date, end: dt.date, convention: str, anchor: dt.date | None = None) -> float:
    """Accrual fraction from start to end. `anchor` = coupon date closing the period (SEBI)."""
    if end < start:
        raise ValueError("end before start")
    if convention == SEBI_ACT_ACT:
        return (end - start).days / sebi_denominator(anchor or end)
    if convention == ACT_365F:
        return (end - start).days / 365.0
    if convention == THIRTY_E_360:
        d1 = min(start.day, 30)
        d2 = min(end.day, 30)
        days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        return days / 360.0
    raise ValueError(f"unknown day-count convention {convention!r}")


def is_business_day(d: dt.date, holidays: frozenset[dt.date] = frozenset()) -> bool:
    return d.weekday() < 5 and d not in holidays


def adjust(d: dt.date, rule: str = "following", holidays: frozenset[dt.date] = frozenset()) -> dt.date:
    """SEBI: coupon on a holiday -> next working day; maturity on a holiday -> previous working day."""
    step = 1 if rule == "following" else -1
    while not is_business_day(d, holidays):
        d = d + dt.timedelta(days=step)
    return d
