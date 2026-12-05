"""Command line: `pramaan run | generate | explain | bench`."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time
import tomllib

import numpy as np
import pandas as pd

from . import __version__
from .metrics import flat_table, summarize
from .pipeline import Config, build_market, price_table, run
from .schema import load, validate
from .synth import SynthConfig, generate, write

ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_config(path) -> tuple[Config, dict]:
    raw = tomllib.loads(pathlib.Path(path).read_text()) if path else {}
    ev = raw.pop("evaluation", {})
    if "alphas" in raw:
        raw["alphas"] = tuple(raw["alphas"])
    return Config(**raw), ev


def _synthetic_run(sc: SynthConfig, cfg: Config):
    d = generate(sc)
    clean, q = validate({k: d[k] for k in ("bonds", "trades", "ratings", "curve")})
    mk, q = build_market(clean, q)
    r = run(mk, cfg, truth=d["truth"])
    return summarize(r, cfg.alphas, shock_day=sc.shock_day), r


def _row(name, s):
    lv = s["levels"]
    row = dict(scenario=name, n_trades=s["n_test_trades"], mae_bp=s["mae_bp"]["pramaan"])
    for k in ("80%", "90%", "95%"):
        row[f"cov_{k}"] = lv[k]["coverage"]
    row["abstain_90"] = lv["90%"]["abstain_rate"]
    if "post_shock_20d_miscoverage_90" in s:
        row["post_shock_miscov_90"] = s["post_shock_20d_miscoverage_90"]["with_aci"]
    if "synthetic_truth" in s:
        row["never_traded_cov_90"] = s["synthetic_truth"]["never_traded_today_coverage"]["90%"]["weighted"]
    return row


def cmd_run(a) -> int:
    t0 = time.perf_counter()
    cfg, evcfg = load_config(a.config)
    out = pathlib.Path(a.out); (out / "report").mkdir(parents=True, exist_ok=True)
    if a.synthetic is not None:
        sc = SynthConfig(seed=a.synthetic)
        d = generate(sc); data_dir = out / "synthetic_input"; write(d, data_dir)
    else:
        data_dir = pathlib.Path(a.data)
    meta_f = data_dir / "meta.json"
    meta = json.loads(meta_f.read_text()) if meta_f.exists() else {}
    clean, quarantine = load(data_dir)
    mk, quarantine = build_market(clean, quarantine)
    truth_f = data_dir / "_truth" / "truth.csv.gz"
    truth = pd.read_csv(truth_f, parse_dates=["date"]) if truth_f.exists() else None
    if truth is not None:
        truth["date"] = truth["date"].dt.date
    r = run(mk, cfg, truth=truth)
    if r["valuation"] is None:
        print("not enough data to value the universe", file=sys.stderr)
        return 2
    prices = price_table(mk, r["valuation"], cfg.alphas)
    summary = summarize(r, cfg.alphas, shock_day=meta.get("shock_day"))
    _write_components(mk, r["valuation"], prices, out)
    prices.to_csv(out / "prices.csv", index=False, float_format="%.8f")
    screened = r["trades"][r["trades"]["outlier"]].drop(columns=["t", "b", "s", "yhat", "sigma", "outlier"]).astype(str)
    screened.insert(0, "reason", "outlier screen (|trade - model| > max(150bp, 8 sigma))")
    screened.insert(0, "table", "trades")
    quarantine = pd.concat([quarantine, screened], ignore_index=True)
    quarantine.to_csv(out / "quarantine.csv", index=False)
    r["eval"].to_csv(out / "eval_trades.csv", index=False, float_format="%.8f")
    stress_rows, seed_rows = [], []
    if not a.quick:
        for name, sc in (("shock +300bp", SynthConfig(seed=11, shock_bp=300.0)),
                         ("hidden distress (MNAR) = 1.0", SynthConfig(seed=12, hidden_distress=1.0)),
                         ("thin market (liquidity -1.5)", SynthConfig(seed=13, liquidity=-1.5)),
                         ("no shock, clean data", SynthConfig(seed=14, shock_day=None, dirty_rows=False))):
            s, _ = _synthetic_run(sc, cfg); stress_rows.append(_row(name, s))
        for seed in evcfg.get("seeds", []):
            s, _ = _synthetic_run(SynthConfig(seed=int(seed)), cfg); seed_rows.append(_row(f"seed {seed}", s))
    stress, seeds = pd.DataFrame(stress_rows), pd.DataFrame(seed_rows)
    summary["stress"] = stress_rows; summary["out_of_sample_seeds"] = seed_rows
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    h = hashlib.sha256()
    for f in ("prices.csv", "metrics.json"):
        h.update((out / f).read_bytes())
    run_info = dict(version=__version__, run_hash=h.hexdigest(), runtime_s=time.perf_counter() - t0,
                    valuation_date=str(mk.days[r["valuation"]["td"]]), data_dir=str(data_dir),
                    n_bonds=len(mk.bonds), n_trades_valid=int(len(mk.tr)), n_quarantined=int(len(quarantine)))
    from .report import write_report
    write_report(out / "report" / "index.html", summary, r["eval"], prices, quarantine, stress, seeds, run_info,
                 meta.get("shock_day"))
    run_info["runtime_s"] = time.perf_counter() - t0
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2))
    _print_summary(summary, run_info, prices, stress, seeds)
    return 0


def _write_components(mk, val, prices, out):
    live = np.where(val["live"])[0]
    r90 = val["res"][(0.1, "aci")]
    comp = pd.DataFrame(dict(
        isin=mk.bdf["isin"].to_numpy()[live], rf_yield=val["rf"][live], matrix_spread=val["s_mat"][live],
        feature_adj=val["s_feat"][live], issuer_effect=val["ueff"][live],
        issuer_trades_in_window=val["un"][live],
        shrink_factor=val["un"][live] / (val["un"][live] + val["lam"]),
        last_trade_spread=val["s_last"][live], last_trade_age_days=np.where(val["age"][live] > 10 ** 5, np.nan, val["age"][live]),
        model_spread=val["s_m"][live], final_spread=val["s_hat"][live], sigma_hat=val["sig"][live],
        q90=r90["q"][live], group=val["grp"][live], cal_points_in_group=val["n_cal_grp"][val["grp"][live]],
        evidence=prices["evidence"].to_numpy(), abstain=prices["abstain"].to_numpy(),
        abstain_reason=prices["abstain_reason"].to_numpy()))
    comp.to_csv(out / "components.csv", index=False, float_format="%.8f")


def _print_summary(s, info, prices, stress, seeds):
    print(f"Pramaan {info['version']} | valuation {info['valuation_date']} | {info['n_bonds']} bonds | "
          f"{s['n_test_trades']} held-out trades | runtime {info['runtime_s']:.1f}s")
    t = flat_table(s)[["level", "coverage", "ci_lo", "ci_hi", "width_bp", "worst_group", "abstain", "b3"]]
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"MAE bp: pramaan {s['mae_bp']['pramaan']:.1f} | last-trade {s['mae_bp']['b1_last_trade']:.1f} | matrix-only {s['mae_bp']['b2_matrix_only']:.1f}")
    if len(seeds):
        print("\nOut-of-sample seeds:\n" + seeds.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if len(stress):
        print("\nStress scenarios:\n" + stress.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nABSTAIN: {int(prices['abstain'].sum())}/{len(prices)} bonds | run hash {info['run_hash'][:16]}")
    print("Outputs: out/prices.csv, out/components.csv, out/metrics.json, out/report/index.html")


def cmd_generate(a) -> int:
    sc = SynthConfig(seed=a.seed)
    write(generate(sc), a.out)
    pathlib.Path(a.out, "meta.json").write_text(json.dumps(dict(seed=a.seed, shock_day=sc.shock_day,
                                                                generator="pramaan.synth", version=__version__), indent=2))
    print(f"wrote synthetic market (seed {a.seed}) to {a.out}")
    return 0


def cmd_explain(a) -> int:
    comp = pd.read_csv(pathlib.Path(a.out) / "components.csv")
    row = comp[comp["isin"] == a.isin]
    if row.empty:
        print(f"{a.isin}: not found in {a.out}/components.csv (run `pramaan run` first)", file=sys.stderr)
        return 1
    r = row.iloc[0]
    bp = lambda v: f"{v * 1e4:+.1f} bp" if pd.notna(v) else "n/a"
    print(f"{a.isin}  evidence={r.evidence}  group={int(r.group)} ({int(r.cal_points_in_group)} calibration points)")
    print(f"  risk-free yield (same cash flows) {r.rf_yield:.4%}")
    print(f"  matrix spread {bp(r.matrix_spread)}  feature adj {bp(r.feature_adj)}  issuer effect {bp(r.issuer_effect)} "
          f"(shrink {r.shrink_factor:.2f} from {int(r.issuer_trades_in_window)} trades)")
    print(f"  last trade spread {bp(r.last_trade_spread)}  age {r.last_trade_age_days if pd.notna(r.last_trade_age_days) else 'never'} days")
    print(f"  final spread {bp(r.final_spread)}  sigma_hat {r.sigma_hat * 1e4:.1f} bp  90% half-width {r.q90 * r.sigma_hat * 1e4:.1f} bp")
    if r.abstain:
        print(f"  ABSTAIN: {r.abstain_reason}")
    return 0


def cmd_bench(a) -> int:
    from .kernel import Bond, CashflowBook, dirty_price, ytm
    rng = np.random.default_rng(0)
    n = a.n
    settle = dt.date(2026, 12, 3)
    bonds = [Bond(f"INB{i:09d}", dt.date(2024, 1, 15), dt.date(2027 + int(rng.integers(0, 10)), 1 + int(rng.integers(0, 12)), 15),
                  float(rng.uniform(0.06, 0.12)), int(rng.choice([1, 2, 4]))) for i in range(n)]
    t0 = time.perf_counter(); book = CashflowBook(bonds); t1 = time.perf_counter()
    T, C, acc = book.matrix(settle); t2 = time.perf_counter()
    y_true = rng.uniform(0.05, 0.14, n)
    p = dirty_price(T, C, y_true); t3 = time.perf_counter()
    y = ytm(T, C, p); t4 = time.perf_counter()
    print(f"{n} bonds | schedule build {t1 - t0:.2f}s (one-off, cacheable) | slice {t2 - t1:.3f}s | "
          f"price {n / (t3 - t2):,.0f} bonds/s | yield solve {n / (t4 - t3):,.0f} bonds/s | "
          f"max round-trip error {np.max(np.abs(y - y_true)):.1e}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="pramaan", description="Illiquid bond valuation with calibrated uncertainty")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="value the universe, evaluate, write report")
    r.add_argument("--data", default=str(ROOT / "data" / "sample"))
    r.add_argument("--out", default="out")
    r.add_argument("--config", default=str(ROOT / "configs" / "default.toml"))
    r.add_argument("--synthetic", type=int, default=None, help="generate a fresh market with this seed instead")
    r.add_argument("--quick", action="store_true", help="skip stress scenarios and seed sweep")
    g = sub.add_parser("generate", help="write a synthetic market"); g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default=str(ROOT / "data" / "sample"))
    e = sub.add_parser("explain", help="show how a bond's price was built"); e.add_argument("isin")
    e.add_argument("--out", default="out")
    b = sub.add_parser("bench", help="kernel throughput"); b.add_argument("--n", type=int, default=100_000)
    a = p.parse_args(argv)
    return {"run": cmd_run, "generate": cmd_generate, "explain": cmd_explain, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
