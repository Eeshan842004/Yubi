"""K1-K5: pricing-kernel invariants and SEBI golden cases."""
import datetime as dt

import numpy as np
import pytest
from hypothesis import given, strategies as st

from pramaan.daycount import (ACT_365F, SEBI_ACT_ACT, THIRTY_E_360, adjust, sebi_denominator, year_fraction)
from pramaan.kernel import (Bond, CashflowBook, build_matrix, cashflows, dirty_price, macaulay_duration,
                            modified_duration, price_bond, schedule, ytm)

SETTLE = dt.date(2026, 12, 3)

bond_st = st.builds(
    lambda yrs, months, cpn, freq, conv, age: Bond(
        "INE000000001", SETTLE - dt.timedelta(days=age),
        dt.date(SETTLE.year + yrs, 1 + months, 15), cpn, freq, conv),
    st.integers(1, 15), st.integers(0, 11), st.floats(0.0, 0.2), st.sampled_from([1, 2, 4, 12]),
    st.sampled_from([SEBI_ACT_ACT, ACT_365F, THIRTY_E_360]), st.integers(1, 2000))


@given(bond_st, st.floats(-0.02, 0.4), st.floats(1e-4, 0.05))
def test_K1_price_strictly_decreasing_and_duration_positive(b, y, dy):
    T, C, _ = build_matrix([b], SETTLE)
    assert dirty_price(T, C, y + dy)[0] < dirty_price(T, C, y)[0]
    assert modified_duration(T, C, np.array([y]))[0] > 0


@given(bond_st, st.floats(-0.02, 0.4))
def test_K2_yield_price_round_trip(b, y):
    T, C, _ = build_matrix([b], SETTLE)
    p = dirty_price(T, C, y)
    assert abs(ytm(T, C, p)[0] - y) < 1e-10


@given(bond_st, st.floats(0.0, 0.3))
def test_K3_dirty_equals_clean_plus_accrued(b, y):
    r = price_bond(b, SETTLE, y)
    assert r["dirty"] == pytest.approx(r["clean"] + r["accrued"], abs=1e-12)
    assert r["accrued"] >= 0


def test_K3_accrued_zero_on_coupon_date():
    b = Bond("INE000000002", dt.date(2024, 6, 15), dt.date(2029, 6, 15), 0.09, 1)
    on_coupon = dt.date(2026, 6, 15)
    _, _, _, acc = cashflows(b, on_coupon)
    assert acc == 0.0


def test_K4_sebi_leap_year_coupon_golden():
    # Rs 10 lakh at 9% over a 182-day period whose one-year window contains 29 Feb 2024 -> 44,754.10
    start, end = dt.date(2024, 3, 1), dt.date(2024, 8, 30)
    assert (end - start).days == 182 and sebi_denominator(end) == 366
    amt = 1_000_000 * 0.09 * year_fraction(start, end, SEBI_ACT_ACT, anchor=end)
    assert round(amt, 2) == 44754.10
    assert sebi_denominator(dt.date(2025, 8, 30)) == 365


def test_K4_holiday_moves_payment_not_accrual():
    # coupon date 2026-11-15 is a Sunday: paid Monday 16th, coupon amount unchanged
    b = Bond("INE000000003", dt.date(2023, 11, 15), dt.date(2028, 11, 15), 0.08, 1)
    dates, amts, pays, _ = cashflows(b, dt.date(2026, 10, 1))
    assert dates[0] == dt.date(2026, 11, 15) and pays[0] == dt.date(2026, 11, 16)
    assert amts[0] == pytest.approx(8.0 * 365 / 365)
    assert adjust(dt.date(2028, 11, 18), "preceding") == dt.date(2028, 11, 17)  # maturity on Saturday


def test_K4_thirty_e_360():
    assert year_fraction(dt.date(2026, 1, 31), dt.date(2026, 7, 31), THIRTY_E_360) == pytest.approx(0.5)


def test_K4_coupons_sum_schedule():
    b = Bond("INE000000004", dt.date(2025, 3, 10), dt.date(2030, 3, 10), 0.1, 2, ACT_365F)
    assert len(schedule(b)) == 10
    dates, amts, _, _ = cashflows(b, dt.date(2025, 3, 11))
    assert amts.sum() == pytest.approx(100 + sum(10 * (d - p).days / 365 for p, d in zip(
        [dt.date(2025, 3, 10)] + dates[:-1], dates)))


@pytest.mark.parametrize("price, expect", [(20.0, None), (101.0, None), (60.0, None)])
def test_K5_solver_edge_cases(price, expect):
    b = Bond("INE000000005", dt.date(2024, 1, 1), dt.date(2036, 1, 1), 0.0, 1)  # zero coupon, deep discount
    T, C, _ = build_matrix([b], SETTLE)
    y = ytm(T, C, price)
    assert dirty_price(T, C, y)[0] == pytest.approx(price, rel=1e-10)


def test_K5_one_day_to_maturity_and_out_of_range():
    b = Bond("INE000000006", dt.date(2024, 12, 4), dt.date(2026, 12, 4), 0.08, 1)
    T, C, _ = build_matrix([b], SETTLE)
    assert np.isfinite(ytm(T, C, dirty_price(T, C, 0.07)))
    with pytest.raises(ValueError):
        ytm(T, C, 10_000.0)


def test_K5_invalid_bond_rejected():
    with pytest.raises(ValueError):
        Bond("X", dt.date(2027, 1, 1), dt.date(2026, 1, 1), 0.08)
    with pytest.raises(ValueError):
        Bond("X", dt.date(2024, 1, 1), dt.date(2026, 1, 1), 0.08, freq=3)


@given(st.lists(bond_st, min_size=1, max_size=8))
def test_cashflow_book_matches_scalar_path(bonds):
    T1, C1, a1 = build_matrix(bonds, SETTLE)
    T2, C2, a2 = CashflowBook(bonds).matrix(SETTLE)
    p1 = dirty_price(T1, C1, 0.08); p2 = dirty_price(T2, C2, 0.08)
    np.testing.assert_allclose(p1, p2, rtol=1e-12)
    np.testing.assert_allclose(a1, a2, atol=1e-10)


def test_macaulay_is_elasticity_wrt_gross_yield():
    b = Bond("INE000000007", dt.date(2025, 1, 1), dt.date(2031, 1, 1), 0.08, 1, ACT_365F)
    T, C, _ = build_matrix([b], dt.date(2026, 1, 1))
    y, h = 0.1, 1e-6
    p = lambda yy: dirty_price(T, C, yy)[0]
    elastic = -(np.log(p(y + h)) - np.log(p(y - h))) / (np.log(1 + y + h) - np.log(1 + y - h))
    assert macaulay_duration(T, C, np.array([y]))[0] == pytest.approx(elastic, rel=1e-6)
