"""Input loading and validation. Bad rows are quarantined with a reason — never a crash.

Input schema (CSV, ISO dates) — see README "Input data":
  bonds.csv   isin, issuer, sector, issue_date, maturity, coupon (decimal), freq, daycount,
              issue_size_cr, secured
  trades.csv  date, isin, yield (decimal), clean_price, size_cr
  ratings.csv issuer, date, rating          (rating events; first row = initial rating)
  curve.csv   date, b0, b1, b2, b3, t1, t2  (CCIL NSS parameters, percent)
"""
from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd

from .daycount import CONVENTIONS
from .synth import RATINGS

ISIN_RE = re.compile(r"^IN[A-Z0-9]{10}$")
MIN_LOT_CR = 5.0  # AMFI marketable-lot threshold for secondary trades (Rs crore)
REQUIRED = {
    "bonds": ["isin", "issuer", "sector", "issue_date", "maturity", "coupon", "freq", "daycount", "issue_size_cr"],
    "trades": ["date", "isin", "yield", "size_cr"],
    "ratings": ["issuer", "date", "rating"],
    "curve": ["date", "b0", "b1", "b2", "b3", "t1", "t2"],
}


class SchemaError(ValueError):
    pass


def _q(df: pd.DataFrame, mask, table: str, reason: str, sink: list) -> pd.DataFrame:
    mask = np.asarray(mask, dtype=bool)
    if mask.any():
        bad = df[mask].copy()
        bad.insert(0, "reason", reason)
        bad.insert(0, "table", table)
        sink.append(bad.astype(str))
    return df[~mask]


def validate(raw: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    sink: list[pd.DataFrame] = []
    for name, cols in REQUIRED.items():
        if name not in raw:
            raise SchemaError(f"missing input table: {name}")
        missing = [c for c in cols if c not in raw[name].columns]
        if missing:
            raise SchemaError(f"{name}: missing columns {missing}")

    b = raw["bonds"].copy()
    for c in ("issue_date", "maturity"):
        b[c] = pd.to_datetime(b[c], errors="coerce").dt.date
    for c in ("coupon", "freq", "issue_size_cr"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b = _q(b, ~b["isin"].astype(str).str.match(ISIN_RE), "bonds", "malformed ISIN", sink)
    b = _q(b, b[["issue_date", "maturity", "coupon", "freq", "issue_size_cr"]].isna().any(axis=1),
           "bonds", "missing or unparseable field", sink)
    b = _q(b, ~b["coupon"].between(0, 0.5), "bonds", "coupon outside [0, 50%]", sink)
    b = _q(b, ~(b["maturity"] > b["issue_date"]), "bonds", "maturity not after issue", sink)
    b = _q(b, ~b["freq"].isin([1, 2, 4, 12]), "bonds", "unsupported coupon frequency", sink)
    b = _q(b, ~b["daycount"].isin(CONVENTIONS), "bonds", "unknown day-count convention", sink)
    b = _q(b, ~(b["issue_size_cr"] > 0), "bonds", "non-positive issue size", sink)
    b = _q(b, b["isin"].duplicated(keep="first"), "bonds", "duplicate ISIN", sink)
    b["freq"] = b["freq"].astype(int)

    r = raw["ratings"].copy()
    r["date"] = pd.to_datetime(r["date"], errors="coerce").dt.date
    r = _q(r, r["date"].isna(), "ratings", "unparseable date", sink)
    r = _q(r, ~r["rating"].isin(RATINGS), "ratings", "unknown rating", sink)

    c = raw["curve"].copy()
    c["date"] = pd.to_datetime(c["date"], errors="coerce").dt.date
    num = ["b0", "b1", "b2", "b3", "t1", "t2"]
    c[num] = c[num].apply(pd.to_numeric, errors="coerce")
    c = _q(c, c[num].isna().any(axis=1) | (c["t1"] <= 0) | (c["t2"] <= 0) | c["date"].isna(),
           "curve", "invalid NSS parameters", sink)
    if c.empty:
        raise SchemaError("no valid curve rows")

    t = raw["trades"].copy()
    t["date"] = pd.to_datetime(t["date"], errors="coerce").dt.date
    for col in ("yield", "size_cr"):
        t[col] = pd.to_numeric(t[col], errors="coerce")
    t = _q(t, t[["date", "yield", "size_cr"]].isna().any(axis=1), "trades", "missing or unparseable field", sink)
    t = _q(t, ~t["isin"].isin(set(b["isin"])), "trades", "unknown ISIN", sink)
    t = _q(t, ~t["yield"].between(-0.05, 0.5), "trades", "yield outside [-5%, 50%]", sink)
    t = _q(t, t.duplicated(keep="first"), "trades", "exact duplicate trade", sink)
    t = _q(t, t["size_cr"] < MIN_LOT_CR, "trades", f"below marketable lot ({MIN_LOT_CR:g} cr)", sink)
    mat = dict(zip(b["isin"], b["maturity"]))
    t = _q(t, [d >= mat[i] for d, i in zip(t["date"], t["isin"])], "trades", "trade on/after maturity", sink)

    quarantine = pd.concat(sink, ignore_index=True) if sink else pd.DataFrame(columns=["table", "reason"])
    clean = dict(bonds=b.reset_index(drop=True), trades=t.reset_index(drop=True),
                 ratings=r.reset_index(drop=True), curve=c.sort_values("date").reset_index(drop=True))
    return clean, quarantine


def load(data_dir) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    d = pathlib.Path(data_dir)
    raw = {}
    for name in REQUIRED:
        f = d / f"{name}.csv"
        if not f.exists():
            raise SchemaError(f"missing input file {f}")
        raw[name] = pd.read_csv(f, dtype={"isin": str, "issuer": str})
    return validate(raw)
