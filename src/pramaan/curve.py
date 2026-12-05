"""Risk-free curve: Nelson-Siegel-Svensson zero rates (CCIL publishes daily parameters, in %).

The risk-free yield for a corporate bond is computed on the *same cash flows*
(price them off the zero curve, then solve the yield with the kernel), so the spread
is like-for-like: spread = bond yield - risk-free yield of identical cash flows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernel import ytm


@dataclass(frozen=True)
class NSS:
    b0: float
    b1: float
    b2: float
    b3: float
    t1: float
    t2: float

    def zero(self, m) -> np.ndarray:
        """Zero rate (decimal, annual compounding) at maturity m years; m -> 0 limit handled."""
        m = np.maximum(np.asarray(m, dtype=float), 1e-6)
        x1, x2 = m / self.t1, m / self.t2
        f1 = (1 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)
        f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
        return (self.b0 + self.b1 * f1 + self.b2 * f2 + self.b3 * f3) / 100.0

    @classmethod
    def from_row(cls, r) -> "NSS":
        return cls(float(r["b0"]), float(r["b1"]), float(r["b2"]), float(r["b3"]),
                   float(r["t1"]), float(r["t2"]))


def riskfree_yield(curve: NSS, T: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Yield of the risk-free bond with identical cash flows (padded T, C)."""
    z = curve.zero(np.where(T > 0, T, 1.0))
    df = np.where(C != 0, (1.0 + z) ** (-T), 0.0)
    dirty = (C * df).sum(axis=1)
    return ytm(T, C, dirty)
