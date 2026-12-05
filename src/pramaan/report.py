"""Offline HTML report (single file, figures embedded as base64 PNG)."""
from __future__ import annotations

import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ALPHAS = (0.5, 0.2, 0.1, 0.05)


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_calibration(ev: pd.DataFrame) -> str:
    nominal = [1 - a for a in ALPHAS]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0.4, 1], [0.4, 1], color="#999", lw=1, ls="--", label="perfect calibration")
    series = [("Pramaan (conformal)", "cov_{a}", "#1f6feb", "o"),
              ("Same model, Gaussian", "cov_b3_{a}", "#d29922", "s"),
              ("Last trade, Gaussian", "cov_b1_{a}", "#8250df", "^"),
              ("Matrix only, Gaussian", "cov_b2_{a}", "#cf222e", "v")]
    for name, col, c, m in series:
        ax.plot(nominal, [ev[col.format(a=a)].mean() for a in ALPHAS], marker=m, color=c, label=name)
    ax.set_xlabel("nominal coverage"); ax.set_ylabel("empirical coverage on held-out trades")
    ax.set_title("Only the conformal intervals sit on the diagonal")
    ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3)
    return _png(fig)


def fig_rolling(ev: pd.DataFrame, shock_day: int | None) -> str:
    g = ev.groupby("t").agg(aci=("cov_0.1", "mean"), fixed=("cov_fixed_0.1", "mean"), n=("y", "size"))
    roll = g[["aci", "fixed"]].rolling(5, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(roll.index, roll["aci"], color="#1f6feb", label="with ACI")
    ax.plot(roll.index, roll["fixed"], color="#cf222e", alpha=0.8, label="without ACI")
    ax.axhline(0.9, color="#999", ls="--", lw=1)
    if shock_day is not None:
        ax.axvline(shock_day, color="#d29922", lw=1.2, label="spread shock")
    ax.set_ylim(max(0.0, float(roll.min().min()) - 0.05), 1.02); ax.set_xlabel("trading day index"); ax.set_ylabel("90% coverage, 5-day mean")
    ax.set_title("Coverage through the regime shock")
    ax.legend(fontsize=8, frameon=False, loc="lower left"); ax.grid(alpha=0.3)
    return _png(fig)


def fig_groups(ev: pd.DataFrame) -> str:
    names = [f"{b}/{l}" for b in ("AAA-AA+", "AA-A+", "A&below") for l in ("illiq", "semi", "liquid")]
    g = ev.groupby("grp").agg(cov=("cov_0.1", "mean"), glob=("cov_nomondrian_0.1", "mean"), n=("y", "size"))
    g = g[g["n"] >= 20]
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(x - 0.2, g["cov"], 0.4, color="#1f6feb", label="per-group (Mondrian)")
    ax.bar(x + 0.2, g["glob"], 0.4, color="#bbb", label="one global quantile")
    ax.axhline(0.9, color="#333", ls="--", lw=1)
    ax.set_xticks(x, [f"{names[i]}\nn={n}" for i, n in zip(g.index, g["n"])], fontsize=7)
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("90% coverage"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Per-group calibration keeps every group near 90%")
    return _png(fig)


def _table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            s = (f.format(v) if f and isinstance(v, (int, float, np.floating)) and np.isfinite(v) else str(v))
            cells.append(f"<td>{html.escape(s)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_report(path, summary: dict, ev: pd.DataFrame, prices: pd.DataFrame, quarantine: pd.DataFrame,
                 stress: pd.DataFrame, seeds: pd.DataFrame, run_info: dict, shock_day: int | None) -> None:
    from .metrics import flat_table
    lv = flat_table(summary)
    pct = {c: "{:.3f}" for c in ("coverage", "ci_lo", "ci_hi", "worst_group", "abstain", "stale_then_traded", "b1", "b2", "b3")}
    pct.update(width_bp="{:.1f}", interval_score_bp="{:.1f}")
    shown = prices.sort_values("isin").head(25)[["isin", "rating", "tenor_yrs", "yield_hat", "clean",
                                                  "clean_lo_90", "clean_hi_90", "evidence", "abstain"]]
    qc = quarantine["reason"].value_counts().rename_axis("reason").reset_index(name="rows") if len(quarantine) else pd.DataFrame(columns=["reason", "rows"])
    css = ("body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;color:#1f2328;padding:0 12px}"
           "table{border-collapse:collapse;font-size:13px;margin:8px 0 18px}td,th{border:1px solid #d0d7de;padding:4px 8px;text-align:right}"
           "th{background:#f6f8fa}h2{border-bottom:1px solid #d0d7de;padding-bottom:4px;margin-top:28px}.note{color:#57606a;font-size:13px}")
    st = summary.get("synthetic_truth", {})
    nt = st.get("never_traded_today_coverage", {})
    nt_df = pd.DataFrame([dict(level=k, weighted=v["weighted"], unweighted=v["unweighted"]) for k, v in nt.items()])
    parts = [f"<html><head><meta charset='utf-8'><title>Pramaan report</title><style>{css}</style></head><body>",
             "<h1>Pramaan: illiquid bond valuation with calibrated uncertainty</h1>",
             f"<p class='note'>Run hash <code>{run_info['run_hash'][:16]}</code> · valuation date {run_info['valuation_date']} · "
             f"{summary['n_test_trades']} held-out trades over {summary['n_test_days']} walk-forward days · runtime {run_info['runtime_s']:.1f}s</p>",
             "<h2>Coverage on held-out trades (sample data)</h2>", _table(lv, pct),
             f"<p class='note'>MAE (bp): Pramaan {summary['mae_bp']['pramaan']:.1f} · last trade {summary['mae_bp']['b1_last_trade']:.1f} · "
             f"matrix only {summary['mae_bp']['b2_matrix_only']:.1f}. b1/b2/b3 = Gaussian-interval baselines.</p>",
             f"<img src='data:image/png;base64,{fig_calibration(ev)}'>",
             f"<img src='data:image/png;base64,{fig_groups(ev)}'>",
             f"<img src='data:image/png;base64,{fig_rolling(ev, shock_day)}'>"]
    if "post_shock_20d_miscoverage_90" in summary:
        p = summary["post_shock_20d_miscoverage_90"]
        parts.append(f"<p class='note'>20 days after the shock, 90% miscoverage: with ACI {p['with_aci']:.3f}, without {p['without_aci']:.3f} (target 0.100).</p>")
    if len(nt_df):
        parts += ["<h2>Never-traded bonds (synthetic counterfactual trades)</h2>", _table(nt_df, {"weighted": "{:.3f}", "unweighted": "{:.3f}"}),
                  f"<p class='note'>Tier B: holds only if trading depends on observed features. MAE vs hidden truth, all bonds: {st['mae_vs_truth_bp_all_bonds']:.1f} bp.</p>"]
    parts += ["<h2>Out-of-sample seeds (fixed in advance)</h2>", _table(seeds, {c: "{:.3f}" for c in seeds.columns if c.startswith("cov")} | {"mae_bp": "{:.1f}"}),
              "<h2>Stress scenarios</h2>", _table(stress, {c: "{:.3f}" for c in stress.columns if c not in ("scenario", "n_trades", "mae_bp")} | {"mae_bp": "{:.1f}"}),
              "<h2>Valuation output (first 25 bonds)</h2>", _table(shown, {"yield_hat": "{:.4%}", "clean": "{:.3f}", "clean_lo_90": "{:.3f}", "clean_hi_90": "{:.3f}"}),
              f"<p class='note'>{int(prices['abstain'].sum())} of {len(prices)} bonds flagged ABSTAIN (no guarantee applies; reference interval shown).</p>",
              "<h2>Quarantined input rows</h2>", _table(qc), "</body></html>"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
