"""Throughput guard: the vectorised kernel prices and solves 100k bonds well inside the budget."""
import datetime as dt
import time

import numpy as np

from pramaan.kernel import Bond, CashflowBook, dirty_price, ytm


def test_kernel_100k_bonds_under_budget():
    rng = np.random.default_rng(0)
    n = 100_000
    bonds = [Bond(f"INB{i:09d}", dt.date(2024, 1, 15), dt.date(2027 + int(rng.integers(0, 10)), 6, 15),
                  float(rng.uniform(0.06, 0.12)), 1) for i in range(n)]
    book = CashflowBook(bonds)
    t0 = time.perf_counter()
    T, C, _ = book.matrix(dt.date(2026, 12, 3))
    y0 = rng.uniform(0.05, 0.14, n)
    y = ytm(T, C, dirty_price(T, C, y0))
    elapsed = time.perf_counter() - t0
    assert np.max(np.abs(y - y0)) < 1e-10
    assert elapsed < 10.0, elapsed
