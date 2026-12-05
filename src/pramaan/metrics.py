"""Summary metrics with honest uncertainty: Wilson intervals on empirical coverage."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def summarize(r: dict, alphas=(0.5, 0.2, 0.1, 0.05), shock_day: int | None = None) -> dict:
    ev = r["eval"]
    out: dict = {"n_test_trades": int(len(ev)), "n_test_days": int(ev["t"].nunique()) if len(ev) else 0}
    out["n_outliers_screened"] = int(r["trades"]["outlier"].sum())
    ae = (ev["y"] - ev["yhat"]).abs() * 1e4
    out["mae_bp"] = {"pramaan": float(ae.mean()), "b1_last_trade": float((ev["y"] - ev["b1"]).abs().mean() * 1e4),
                     "b2_matrix_only": float((ev["y"] - ev["b2"]).abs().mean() * 1e4)}
    lv = {}
    for a in alphas:
        k = int(ev[f"cov_{a}"].sum()); n = len(ev)
        lo, hi = wilson(k, n)
        grp = ev.groupby("grp")[f"cov_{a}"].agg(["mean", "size"])
        grp = grp[grp["size"] >= 50]
        stale = ev[ev["stale"]]
        lv[f"{int(round((1 - a) * 100))}%"] = {
            "coverage": k / n, "wilson95": [lo, hi],
            "mean_width_bp": float(ev[f"width_{a}"].mean() * 1e4),
            "interval_score_bp": float(ev[f"is_{a}"].mean() * 1e4),
            "worst_group_coverage": float(grp["mean"].min()) if len(grp) else math.nan,
            "abstain_rate": float(ev[f"abst_{a}"].mean()),
            "stale_then_traded_coverage": float(stale[f"cov_{a}"].mean()) if len(stale) else math.nan,
            "n_stale_then_traded": int(len(stale)),
            "ablation_no_aci": float(ev[f"cov_fixed_{a}"].mean()),
            "ablation_no_mondrian": float(ev[f"cov_nomondrian_{a}"].mean()),
            "ablation_no_weighting": float(ev[f"cov_noweight_{a}"].mean()),
            "baseline_b1_gaussian": float(ev[f"cov_b1_{a}"].mean()),
            "baseline_b2_gaussian": float(ev[f"cov_b2_{a}"].mean()),
            "baseline_b3_model_gaussian": float(ev[f"cov_b3_{a}"].mean()),
            "b3_interval_score_bp": float(ev[f"is_b3_{a}"].mean() * 1e4),
        }
    out["levels"] = lv
    if shock_day is not None and len(ev):
        post = ev[(ev["t"] >= shock_day) & (ev["t"] < shock_day + 20)]
        out["post_shock_20d_miscoverage_90"] = {
            "with_aci": float(1 - post["cov_0.1"].mean()) if len(post) else math.nan,
            "without_aci": float(1 - post["cov_fixed_0.1"].mean()) if len(post) else math.nan,
            "n": int(len(post))}
    te = r.get("truth_eval")
    if te is not None and len(te):
        nt = te[~te["traded"]]
        out["synthetic_truth"] = {
            "mae_vs_truth_bp_all_bonds": float(te["err"].abs().mean() * 1e4),
            "never_traded_today_coverage": {f"{int(round((1 - a) * 100))}%": {
                "weighted": float(nt[f"tcov_{a}"].mean()), "unweighted": float(nt[f"tcov_noweight_{a}"].mean())}
                for a in alphas},
            "n_bond_days": int(len(te))}
    return out


def flat_table(summary: dict) -> pd.DataFrame:
    rows = []
    for lvl, m in summary["levels"].items():
        rows.append(dict(level=lvl, coverage=m["coverage"], ci_lo=m["wilson95"][0], ci_hi=m["wilson95"][1],
                         width_bp=m["mean_width_bp"], interval_score_bp=m["interval_score_bp"],
                         worst_group=m["worst_group_coverage"], abstain=m["abstain_rate"],
                         stale_then_traded=m["stale_then_traded_coverage"],
                         b1=m["baseline_b1_gaussian"], b2=m["baseline_b2_gaussian"], b3=m["baseline_b3_model_gaussian"]))
    return pd.DataFrame(rows)
