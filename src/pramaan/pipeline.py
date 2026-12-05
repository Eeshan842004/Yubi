"""Walk-forward engine: fit -> predict -> screen -> calibrate -> evaluate, one day at a time.

Causality: the model used on day t is fitted only on trades dated < t; calibration
scores for day t come from days [t-C, t) whose predictions were themselves made
causally. Ground truth (synthetic only) is read by the evaluator and never by the model.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import calib as cb
from . import model as md
from .curve import NSS, riskfree_yield
from .kernel import Bond, CashflowBook, dirty_price, modified_duration
from .synth import RATINGS

Z = {0.5: 0.6744897501960817, 0.2: 1.2815515655446004, 0.1: 1.6448536269514722, 0.05: 1.959963984540054}


@dataclass
class Config:
    lookback: int = 60          # business days of trades used to fit the point model
    cal_window: int = 40        # business days of calibration scores
    warmup: int = 20            # first day with predictions
    alphas: tuple = (0.5, 0.2, 0.1, 0.05)
    aci: bool = True
    gamma: float = 0.05
    weighting: bool = True
    ess_min: float = 30.0
    outlier_bp: float = 150.0   # AMFI-style outlier screen: |trade - model| > max(150bp, k*sigma)
    outlier_k: float = 8.0
    prop_every: int = 5         # refit trading-propensity model every n days
    stale_days: int = 30        # "stale-then-traded" canary threshold (business days)
    recent_days: int = 3        # trades used for the market-level move adjustment
    decay_halflife: float | None = 10.0  # fixed time-decay weights on calibration scores (None = plain split).
    # Weights depend only on timestamps (data-independent), so under exchangeability coverage
    # stays >= 1-a (Barber, Candes, Ramdas & Tibshirani 2023, non-exchangeable conformal).


@dataclass
class Market:
    bonds: list
    bdf: pd.DataFrame
    days: list
    rf: np.ndarray           # D x B risk-free yield of identical cash flows (nan = not live)
    tenor: np.ndarray        # D x B
    notch: np.ndarray        # D x B (-1 = no rating)
    live: np.ndarray         # D x B bool
    tr: pd.DataFrame         # trades with t, b, y, s
    issuer_idx: np.ndarray
    n_issuers: int
    log_size: np.ndarray
    age: np.ndarray          # D x B years since issue
    feat: np.ndarray         # B x k static bond features for the residual regression
    recent_rc: np.ndarray    # D x B rating changed in last 30 business days
    book: CashflowBook = field(repr=False)
    curves: list = field(repr=False, default_factory=list)


def build_market(clean: dict[str, pd.DataFrame], quarantine: pd.DataFrame):
    bdf = clean["bonds"].sort_values("isin").reset_index(drop=True)
    bonds = [Bond(r.isin, r.issue_date, r.maturity, float(r.coupon), int(r.freq), r.daycount)
             for r in bdf.itertuples()]
    book = CashflowBook(bonds)
    cdf = clean["curve"].drop_duplicates("date", keep="last").sort_values("date")
    days = list(cdf["date"])
    curves = [NSS.from_row(r) for _, r in cdf.iterrows()]
    D, B = len(days), len(bonds)
    issue = np.array([b.issue_date.toordinal() for b in bonds])
    mat = np.array([b.maturity.toordinal() for b in bonds])
    dord = np.array([d.toordinal() for d in days])
    live = (issue[None, :] < dord[:, None]) & (mat[None, :] > dord[:, None])
    rf = np.full((D, B), np.nan)
    for t, (d, c) in enumerate(zip(days, curves)):
        idx = np.where(live[t])[0]
        if idx.size:
            T, C, _ = book.matrix(d, idx)
            rf[t, idx] = riskfree_yield(c, T, C)
    tenor = (mat[None, :] - dord[:, None]) / 365.0
    age = (dord[:, None] - issue[None, :]) / 365.0
    issuers = sorted(bdf["issuer"].unique())
    imap = {k: i for i, k in enumerate(issuers)}
    issuer_idx = bdf["issuer"].map(imap).to_numpy()
    # ratings: forward-fill issuer events onto days
    rnotch = {r: i for i, r in enumerate(RATINGS)}
    inotch = np.full((D, len(issuers)), -1)
    rc_day = np.full((D, len(issuers)), False)
    rt = clean["ratings"][clean["ratings"]["issuer"].isin(imap)].sort_values("date", kind="stable")
    for iss, g in rt.groupby("issuer"):
        i = imap[iss]
        ev = np.searchsorted(dord, [d.toordinal() for d in g["date"]], side="left")
        vals = [rnotch[x] for x in g["rating"]]
        for k, (t0, v) in enumerate(zip(ev, vals)):
            t1 = ev[k + 1] if k + 1 < len(ev) else D
            inotch[t0:t1, i] = v
            if k > 0 and t0 < D:
                rc_day[t0, i] = True
    recent = np.zeros_like(rc_day, dtype=float)
    cs = np.cumsum(rc_day, axis=0)
    recent = (cs - np.vstack([np.zeros((30, len(issuers))), cs[:-30]])[:D]) > 0
    notch = inotch[:, issuer_idx]
    # trades
    tr = clean["trades"].copy()
    dmap = {d: i for i, d in enumerate(days)}
    bmap = {k: i for i, k in enumerate(bdf["isin"])}
    tr["t"] = tr["date"].map(dmap)
    nocurve = tr["t"].isna()
    if nocurve.any():
        bad = tr[nocurve].astype(str)
        bad.insert(0, "reason", "no curve for trade date")
        bad.insert(0, "table", "trades")
        quarantine = pd.concat([quarantine, bad], ignore_index=True)
    tr = tr[~nocurve].copy()
    tr["t"] = tr["t"].astype(int)
    tr["b"] = tr["isin"].map(bmap).astype(int)
    tr["s"] = tr["yield"].to_numpy() - rf[tr["t"], tr["b"]]
    tr = tr[np.isfinite(tr["s"])].sort_values(["t", "b"], kind="stable").reset_index(drop=True)
    size = np.log(bdf["issue_size_cr"].to_numpy())
    zs = (size - size.mean()) / (size.std() + 1e-12)
    sectors = sorted(bdf["sector"].astype(str).unique())
    sec = np.stack([(bdf["sector"].astype(str) == s_).to_numpy(float) for s_ in sectors], axis=1)
    secured = bdf["secured"].astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy(float) \
        if "secured" in bdf else np.zeros(B)
    feat = np.c_[sec - sec.mean(axis=0), zs, zs ** 2 - 1, secured - secured.mean()]
    mk = Market(bonds, bdf, days, rf, tenor, notch, live, tr, issuer_idx, len(issuers), size, age,
                feat, recent[:, issuer_idx], book, curves)
    return mk, quarantine


def _features(mk: Market, t: int, liq: np.ndarray) -> np.ndarray:
    nt = np.maximum(mk.notch[t], 0)
    return np.c_[np.ones(len(mk.bonds)), nt, mk.log_size - mk.log_size.mean(), mk.tenor[t],
                 np.log1p(liq), mk.age[t], mk.recent_rc[t].astype(float)]


def run(mk: Market, cfg: Config = Config(), truth: pd.DataFrame | None = None, valuation: bool = True):
    D, B = len(mk.days), len(mk.bonds)
    L, C, W = cfg.lookback, cfg.cal_window, cfg.warmup
    alphas = list(cfg.alphas)
    tr = mk.tr
    tt, tb, ty, ts = (tr[c].to_numpy() for c in ("t", "b", "yield", "s"))
    nT = len(tr)
    outlier = np.zeros(nT, bool)
    yhat_tr = np.full(nT, np.nan); sig_tr = np.full(nT, np.nan); grp_tr = np.full(nT, -1)
    smodel_tr = np.full(nT, np.nan); xf_tr = np.zeros((nT, 7)); b1_tr = np.full(nT, np.nan)
    b2_tr = np.full(nT, np.nan); stale_tr = np.zeros(nT, bool)
    last_s = np.full(B, np.nan); last_t = np.full(B, -10 ** 6); last_sm = np.full(B, np.nan)
    tr_start = np.searchsorted(tt, np.arange(D + 1), side="left")
    traded_day = np.zeros((D, B), bool)
    traded_day[tt, tb] = True
    truth_y = None
    if truth is not None:
        def _pv(col):
            tp = truth.pivot_table(index="date", columns="isin", values=col)
            return tp.reindex(index=mk.days, columns=mk.bdf["isin"]).to_numpy()
        truth_y = _pv("true_yield")
        cf_y = _pv("cf_trade_yield") if "cf_trade_yield" in truth.columns else truth_y
    # warm-up trades (before the first model fit) get a robust per-rating screen:
    # |spread - median| > max(outlier_bp, k * 1.4826 * MAD) within the same rating notch
    w_idx = np.arange(0, tr_start[W])
    if w_idx.size:
        wn = mk.notch[tt[w_idx], tb[w_idx]]
        for k in np.unique(wn):
            m = w_idx[wn == k]
            med = np.median(ts[m]); mad = 1.4826 * np.median(np.abs(ts[m] - med))
            outlier[m] = np.abs(ts[m] - med) > max(cfg.outlier_bp / 1e4, cfg.outlier_k * mad)
        outlier[w_idx[wn < 0]] = True
    aci = {a: cb.ACI(a, cfg.gamma) for a in alphas}
    beta = None
    eval_rows, truth_rows, daily = [], [], []
    feats_day = {}
    val = None
    for t in range(W, D + 1):
        td = min(t, D - 1)
        lo_i, hi_i = tr_start[max(t - L, 0)], tr_start[t]
        win = np.arange(lo_i, hi_i)
        win = win[~outlier[win]]
        if win.size < 30:
            continue
        nwin = mk.notch[tt[win], tb[win]]
        okn = nwin >= 0
        win, nwin = win[okn], nwin[okn]
        bucket_w = md.tenor_bucket(mk.tenor[tt[win], tb[win]])
        curve, adj = md.fit_matrix(ts[win], nwin, bucket_w)
        resid0 = ts[win] - (curve[nwin] + adj[bucket_w])
        fcoef = md.fit_features(resid0, mk.feat[tb[win]])
        resid = resid0 - mk.feat[tb[win]] @ fcoef
        ueff, uvar, un, sigma2, tau2 = md.fit_issuer(resid, mk.issuer_idx[tb[win]], mk.n_issuers)
        # noise params from consecutive same-bond pairs inside the window
        sm_w = smodel_tr[win]
        order = np.lexsort((tt[win], tb[win]))
        wb, wt, wsr = tb[win][order], tt[win][order], (ts[win] - sm_w)[order]
        same = (wb[1:] == wb[:-1]) & np.isfinite(wsr[1:]) & np.isfinite(wsr[:-1])
        sig_o2, q = md.fit_noise((wsr[1:] - wsr[:-1])[same], (wt[1:] - wt[:-1])[same])
        # predict every bond at day td
        nt_ = mk.notch[td]
        has_r = nt_ >= 0
        ntc = np.maximum(nt_, 0)
        bucket = md.tenor_bucket(mk.tenor[td])
        s_mat = curve[ntc] + adj[bucket]
        s_feat = mk.feat @ fcoef
        s_m = s_mat + s_feat + ueff[mk.issuer_idx]
        # market-level move: latest trades vs the window fit, per rating band, shrunk to global
        rec = win[tt[win] >= t - cfg.recent_days]
        shift = np.zeros(3)
        if rec.size:
            nrec = mk.notch[tt[rec], tb[rec]]
            pred_rec = (curve[nrec] + adj[md.tenor_bucket(mk.tenor[tt[rec], tb[rec]])]
                        + mk.feat[tb[rec]] @ fcoef + ueff[mk.issuer_idx[tb[rec]]])
            e = ts[rec] - pred_rec
            g0 = np.median(e) * rec.size / (rec.size + 10)
            band = md.rating_band(nrec)
            for k in range(3):
                mk_ = band == k
                n_ = mk_.sum()
                shift[k] = (np.median(e[mk_]) * n_ + g0 * 10) / (n_ + 10) if n_ else g0
        s_m = s_m + shift[md.rating_band(ntc)]
        v_m = uvar[mk.issuer_idx] + sigma2
        age = t - last_t
        s_anchor = last_s + (s_m - last_sm)            # market-move adjusted last trade
        v_anchor = sig_o2 + q * age
        s_hat, v_hat = md.combine(s_m, v_m, np.where(age <= 10 ** 5, s_anchor, np.nan), v_anchor)
        sig = np.sqrt(v_hat + sig_o2)
        yhat = mk.rf[td] + s_hat
        liq = np.bincount(tb[win], minlength=B)
        grp = md.group_id(ntc, liq)
        level = np.where(age <= L, 0, np.where(un[mk.issuer_idx] > 0, 1, 2))
        X = _features(mk, td, liq)
        feats_day[t] = X
        b1 = mk.rf[td] + last_s                          # baseline 1: last trade carried
        b1 = np.where(np.isfinite(b1), b1, mk.rf[td] + s_mat)
        b2 = mk.rf[td] + s_mat                           # baseline 2: matrix only
        if t < D:
            idx = np.arange(tr_start[t], tr_start[t + 1])
            bi = tb[idx]
            yhat_tr[idx], sig_tr[idx], grp_tr[idx] = yhat[bi], sig[bi], grp[bi]
            smodel_tr[idx], xf_tr[idx] = s_m[bi], X[bi]
            b1_tr[idx], b2_tr[idx] = b1[bi], b2[bi]
            stale_tr[idx] = age[bi] > cfg.stale_days
            dev = np.abs(ty[idx] - yhat[bi])
            outlier[idx] = (dev > np.maximum(cfg.outlier_bp / 1e4, cfg.outlier_k * sig[bi])) | ~has_r[bi]
        # ---------------- calibration for day t ----------------
        if t >= W + C:
            ci = np.arange(tr_start[t - C], tr_start[t])
            ci = ci[~outlier[ci] & np.isfinite(yhat_tr[ci])]
            sig_eff = sig
            scores = np.abs(ty[ci] - yhat_tr[ci]) / sig_tr[ci]
            g_cal = grp_tr[ci]
            tw = (0.5 ** ((t - tt[ci]) / cfg.decay_halflife)) if cfg.decay_halflife else np.ones(ci.size)

            def Q(sc, wt, al):
                # decayed weights where the group has enough decayed mass for a finite quantile,
                # plain split otherwise; the switch depends on timestamps/counts only, never on scores
                if cfg.decay_halflife and wt.sum() * al >= (1 - al):
                    return float(cb.weighted_quantiles(sc, wt, np.array([1.0]), al)[0])
                return cb.conformal_quantile(sc, al)
            if cfg.weighting:
                if beta is None or (t % cfg.prop_every == 0):
                    days_c = [d for d in range(t - C, t) if d in feats_day]
                    Xs = np.vstack([feats_day[d][mk.live[d]] for d in days_c])
                    ys = np.concatenate([traded_day[d][mk.live[d]] for d in days_c]).astype(float)
                    beta = cb.logistic_fit(Xs, ys)
                p_cal = cb.predict_proba(xf_tr[ci], beta)
                p_now = cb.predict_proba(X, beta)
                w_odds, w_now = (1 - p_cal) / p_cal, (1 - p_now) / p_now
                w_cal = w_odds * tw
            res = {}
            for a in alphas:
                for mode in ("aci", "fixed"):
                    al = min(max(aci[a].level(), 1e-4), 0.9999) if (cfg.aci and mode == "aci") else a
                    q_glob = Q(scores, tw, al)
                    q_u = np.full(B, math.inf); q_f = np.full(B, math.inf)
                    abst = np.zeros(B, bool); reason = np.full(B, "", dtype=object)
                    for g in range(9):
                        m_cal = g_cal == g
                        m_b = grp == g
                        if not m_b.any():
                            continue
                        qg = Q(scores[m_cal], tw[m_cal], al)
                        q_u[m_b] = qg
                        if not np.isfinite(qg):
                            abst[m_b] = True; reason[m_b] = "group too small"
                            q_f[m_b] = q_glob
                            continue
                        qfin = np.full(m_b.sum(), qg)
                        if cfg.weighting:
                            ess = cb.effective_sample_size(w_odds[m_cal])
                            if ess < cfg.ess_min:
                                abst[m_b] = True; reason[m_b] = "degenerate selection weights"
                            else:
                                qw = cb.weighted_quantiles(scores[m_cal], w_cal[m_cal], w_now[m_b], al)
                                qflat = cb.weighted_quantiles(scores[m_cal], w_odds[m_cal], w_now[m_b], al)
                                qw = np.where(np.isfinite(qw), qw, qflat)   # finiteness is weight-only
                                inf_w = ~np.isfinite(qw)
                                qfin = np.maximum(qfin, np.where(inf_w, qg, qw))   # widen-only
                                bidx = np.where(m_b)[0][inf_w]
                                abst[bidx] = True; reason[bidx] = "weighted quantile infinite"
                        q_f[m_b] = qfin
                    abst |= ~has_r
                    reason[~has_r] = "no rating"
                    q_f = np.where(np.isfinite(q_f), q_f, q_glob)
                    res[(a, mode)] = dict(q=q_f, q_u=np.where(np.isfinite(q_u), q_u, q_glob),
                                          q_glob=q_glob, abst=abst, reason=reason)
            # ---------------- evaluate day t ----------------
            if t < D:
                idx = np.arange(tr_start[t], tr_start[t + 1])
                idx = idx[~outlier[idx]]
                if idx.size:
                    bi = tb[idx]
                    rows = dict(t=t, date=mk.days[t], isin=mk.bdf["isin"].to_numpy()[bi], y=ty[idx],
                                yhat=yhat[bi], sig=sig[bi], grp=grp[bi], level=level[bi], stale=stale_tr[idx],
                                b1=b1[bi], b2=b2[bi])
                    resid_cal = ty[ci] - yhat_tr[ci]
                    sd_b1 = np.std(ty[ci] - b1_tr[ci]); sd_b2 = np.std(ty[ci] - b2_tr[ci]);
                    for a in alphas:
                        r_ = res[(a, "aci")]; rf_ = res[(a, "fixed")]
                        w = r_["q"][bi] * sig_eff[bi]
                        rows[f"cov_{a}"] = np.abs(ty[idx] - yhat[bi]) <= w
                        rows[f"width_{a}"] = 2 * w
                        rows[f"is_{a}"] = cb.interval_score(yhat[bi] - w, yhat[bi] + w, ty[idx], a)
                        rows[f"abst_{a}"] = r_["abst"][bi]
                        rows[f"cov_fixed_{a}"] = np.abs(ty[idx] - yhat[bi]) <= rf_["q"][bi] * sig_eff[bi]
                        rows[f"cov_nomondrian_{a}"] = np.abs(ty[idx] - yhat[bi]) <= rf_["q_glob"] * sig_eff[bi]
                        rows[f"cov_noweight_{a}"] = np.abs(ty[idx] - yhat[bi]) <= rf_["q_u"][bi] * sig_eff[bi]
                        z = Z.get(a, 1.96)
                        rows[f"cov_b1_{a}"] = np.abs(ty[idx] - b1[bi]) <= z * sd_b1
                        rows[f"cov_b2_{a}"] = np.abs(ty[idx] - b2[bi]) <= z * sd_b2
                        rows[f"cov_b3_{a}"] = np.abs(ty[idx] - yhat[bi]) <= z * sig[bi]
                        rows[f"is_b3_{a}"] = cb.interval_score(yhat[bi] - z * sig[bi], yhat[bi] + z * sig[bi], ty[idx], a)
                        err = 1.0 - rows[f"cov_{a}"].mean()
                        if cfg.aci:
                            aci[a].update(err)
                    eval_rows.append(pd.DataFrame(rows))
                if truth_y is not None:
                    lv = np.where(mk.live[t] & has_r & np.isfinite(truth_y[t]))[0]
                    trow = dict(t=t, traded=traded_day[t, lv], err=truth_y[t, lv] - yhat[lv],
                                grp=grp[lv], abst=res[(0.1, "aci")]["abst"][lv])
                    for a in alphas:
                        w = res[(a, "aci")]["q"][lv] * sig_eff[lv]
                        trow[f"tcov_{a}"] = np.abs(cf_y[t, lv] - yhat[lv]) <= w
                        wu = res[(a, "fixed")]["q_u"][lv] * sig_eff[lv]
                        trow[f"tcov_noweight_{a}"] = np.abs(cf_y[t, lv] - yhat[lv]) <= wu
                    truth_rows.append(pd.DataFrame(trow))
                daily.append(dict(t=t, date=mk.days[t], **{f"aci_alpha_{a}": aci[a].level() for a in alphas}))
            else:
                val = dict(yhat=yhat, sig=sig_eff, sig_raw=sig, grp=grp, level=level, res=res, rf=mk.rf[td], s_mat=s_mat,
                           s_feat=s_feat, ueff=ueff[mk.issuer_idx], un=un[mk.issuer_idx], lam=sigma2 / tau2, s_last=last_s.copy(),
                           age=age, s_hat=s_hat, s_m=s_m, has_r=has_r, live=mk.live[td], td=td,
                           n_cal_grp=np.bincount(g_cal, minlength=9), sig_o2=sig_o2, q=q)
        # update last-trade anchors with today's clean trades (after screening)
        if t < D:
            idx = np.arange(tr_start[t], tr_start[t + 1])
            idx = idx[~outlier[idx]]
            for j in idx:  # small loop: trades per day
                last_s[tb[j]], last_t[tb[j]], last_sm[tb[j]] = ts[j], t, smodel_tr[j]
    ev = pd.concat(eval_rows, ignore_index=True) if eval_rows else pd.DataFrame()
    trd = pd.concat(truth_rows, ignore_index=True) if truth_rows else None
    out_tr = tr.assign(outlier=outlier, yhat=yhat_tr, sigma=sig_tr)
    return dict(eval=ev, truth_eval=trd, daily=pd.DataFrame(daily), valuation=val, trades=out_tr,
                config=asdict(cfg))


def price_table(mk: Market, val: dict, alphas=(0.5, 0.2, 0.1, 0.05)) -> pd.DataFrame:
    """Valuation-day output: yields, prices, risk and nested intervals for every live bond."""
    d = mk.days[val["td"]]
    live = np.where(val["live"])[0]
    T, C, acc = mk.book.matrix(d, live)
    y = val["yhat"][live]
    dirty = dirty_price(T, C, y)
    out = pd.DataFrame(dict(valuation_date=d, isin=mk.bdf["isin"].to_numpy()[live],
                            issuer=mk.bdf["issuer"].to_numpy()[live],
                            rating=[RATINGS[n] if n >= 0 else "NR" for n in mk.notch[val["td"], live]],
                            tenor_yrs=np.round(mk.tenor[val["td"], live], 3), yield_hat=y,
                            dirty=dirty, accrued=acc, clean=dirty - acc,
                            mod_duration=modified_duration(T, C, y),
                            evidence=[md.LEVELS[k] for k in val["level"][live]],
                            group=val["grp"][live]))
    out["dv01"] = out["mod_duration"] * out["dirty"] * 1e-4
    abst = np.zeros(len(live), bool); reason = np.full(len(live), "", dtype=object)
    for a in sorted(alphas, reverse=True):          # 50% first -> nested by construction
        r = val["res"][(a, "aci")]
        w = r["q"][live] * val["sig"][live]
        pct = int(round((1 - a) * 100))
        out[f"y_lo_{pct}"], out[f"y_hi_{pct}"] = y - w, y + w
        out[f"clean_lo_{pct}"] = dirty_price(T, C, y + w) - acc   # price falls as yield rises
        out[f"clean_hi_{pct}"] = dirty_price(T, C, y - w) - acc
        abst |= r["abst"][live]
        reason = np.where((reason == "") & r["abst"][live], r["reason"][live], reason)
    _enforce_nesting(out)
    out["abstain"] = abst
    out["abstain_reason"] = reason
    return out


def _enforce_nesting(out: pd.DataFrame) -> None:
    """Intervals are nested by construction when quantiles are monotone in level; ACI levels
    can cross on rare days, so take the running hull from inner to outer (only widens)."""
    pcts = [50, 80, 90, 95]
    for inner, outer in zip(pcts[:-1], pcts[1:]):
        for side, fn in (("lo", np.minimum), ("hi", np.maximum)):
            out[f"y_{side}_{outer}"] = fn(out[f"y_{side}_{outer}"], out[f"y_{side}_{inner}"])
        out[f"clean_lo_{outer}"] = np.minimum(out[f"clean_lo_{outer}"], out[f"clean_lo_{inner}"])
        out[f"clean_hi_{outer}"] = np.maximum(out[f"clean_hi_{outer}"], out[f"clean_hi_{inner}"])
