"""Rolling feature computation, FINRA RegSHO enrichment, and sector standardization."""
from __future__ import annotations

from datetime import date
import math

import httpx
import numpy as np
import pandas as pd

from app.strategy.config import (
    BASE_FEATURE_NAMES,
    SAMPLE_PANEL_PATH,
    TRADABLE_UNIVERSE_PATH,
    UNIVERSE_META_PATH,
    WARM_HISTORY_PATH,
    load_base_config,
    load_feature_config,
)


async def fetch_finra_short_vol(symbols: list[str], lookback_days: int = 10) -> pd.DataFrame:
    """Fetch recent FINRA RegSHO CNMSshvol daily short-volume files via httpx."""
    sym_set = set(symbols)
    today = date.today()
    rows: list[tuple[str, date, float, float]] = []
    async with httpx.AsyncClient(timeout=8.0) as client:
        for delta in range(lookback_days):
            dt = date.fromordinal(today.toordinal() - delta)
            if dt.weekday() >= 5:
                continue
            url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{dt.strftime('%Y%m%d')}.txt"
            try:
                resp = await client.get(url)
                if resp.status_code != 200:
                    continue
                for line in resp.text.splitlines()[1:]:
                    parts = line.split("|")
                    if len(parts) >= 5 and parts[1] in sym_set:
                        sv = float(parts[2])
                        tv = float(parts[4])
                        if tv > 0:
                            rows.append((parts[1], dt, sv, tv))
                if rows:
                    break
            except Exception:
                continue
    if not rows:
        return pd.DataFrame(columns=["symbol", "date", "short_vol", "total_vol"])
    return pd.DataFrame(rows, columns=["symbol", "date", "short_vol", "total_vol"])


def _compute_ticker_base_features(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    dv: np.ndarray,
    shares_adj: np.ndarray,
    r_spy: np.ndarray,
    r_sec_ex: np.ndarray,
    eval_tail: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy computation of the 45 base behavioral/technical features on the trailing window."""
    n = len(c)
    out_mat = np.full((n, len(BASE_FEATURE_NAMES)), np.nan, dtype=np.float32)
    is_ma_pinned = np.zeros(n, dtype=bool)
    adv20 = np.full(n, np.nan, dtype=np.float32)
    dil252 = np.full(n, np.nan, dtype=np.float32)
    if n < 60:
        return is_ma_pinned, adv20, dil252, out_mat

    tp = (h + l + c) / 3.0
    hl_r = h - l
    c_safe = np.maximum(c, 1e-8)
    hl_pct = hl_r / c_safe
    clv = np.where(hl_r > 1e-8, (c - l) / np.maximum(hl_r, 1e-8), 0.5)
    log_hl = np.log(np.maximum(h / np.maximum(l, 1e-8), 1.0))
    log_co = np.log(np.maximum(c / np.maximum(o, 1e-8), 1e-8))
    ln2 = math.log(2.0)
    park = (log_hl * log_hl) / (4.0 * ln2)
    gk = np.maximum(0.5 * log_hl * log_hl - (2.0 * ln2 - 1.0) * log_co * log_co, 0.0)

    ret = np.zeros(n, dtype=np.float64)
    ret[1:] = c[1:] / np.maximum(c[:-1], 1e-8) - 1.0
    tr = np.empty(n, dtype=np.float64)
    tr[0] = hl_r[0]
    tr[1:] = np.maximum(hl_r[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))

    # M&A pinning state machine + ADV20 + 252d dilution
    pinned = False
    pin_price = 0.0
    gap_timer = 0
    for t in range(n):
        if t >= 19:
            adv20[t] = float(np.mean(dv[t - 19 : t + 1]))
        if t >= 252 and shares_adj[t] > 0.0 and shares_adj[t - 252] > 0.0:
            dil252[t] = float(shares_adj[t] / shares_adj[t - 252] - 1.0)
        if t >= 5:
            med5 = float(np.median(hl_pct[t - 4 : t + 1]))
            if t >= 1 and (o[t] / max(c[t - 1], 1e-8) - 1.0 > 0.15 or ret[t] > 0.15):
                gap_timer = 10
                pin_price = float(c[t])
            if gap_timer > 0:
                if med5 < 0.005:
                    pinned = True
                    pin_price = float(c[t])
                    gap_timer = 0
                else:
                    gap_timer -= 1
            elif pinned:
                if med5 >= 0.008 or abs(c[t] / max(pin_price, 1e-8) - 1.0) >= 0.05:
                    pinned = False
            is_ma_pinned[t] = pinned

    # Causal 126d 2-factor OLS betas & idiosyncratic return
    beta_m = np.ones(n, dtype=np.float64)
    beta_s = np.ones(n, dtype=np.float64)
    r_idio = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        r_idio[t] = ret[t] - beta_m[t - 1] * r_spy[t] - beta_s[t - 1] * r_sec_ex[t]
        if t >= 60:
            s_idx = max(1, t - 125)
            xm = r_spy[s_idx : t + 1]
            xs = r_sec_ex[s_idx : t + 1]
            yk = ret[s_idx : t + 1]
            s_xx = 1e-4 + float(np.dot(xm, xm))
            s_yy = 1e-4 + float(np.dot(xs, xs))
            s_xy = float(np.dot(xm, xs))
            s_xz = 1e-4 + float(np.dot(xm, yk))
            s_yz = 1e-4 + float(np.dot(xs, yk))
            det = s_xx * s_yy - s_xy * s_xy
            if abs(det) > 1e-12:
                beta_m[t] = min(max((s_yy * s_xz - s_xy * s_yz) / det, -0.5), 3.0)
                beta_s[t] = min(max((-s_xy * s_xz + s_xx * s_yz) / det, -0.5), 3.0)
            else:
                beta_m[t] = beta_m[t - 1]
                beta_s[t] = beta_s[t - 1]

    # Daily share turnover tau[t]
    med_v60 = np.empty(n, dtype=np.float64)
    for t in range(n):
        med_v60[t] = max(float(np.median(v[max(0, t - 59) : t + 1])), 1.0)
    raw_tau = np.where(shares_adj > 0.0, v / np.maximum(shares_adj, 1.0), 0.008 * v / med_v60)
    tau = np.clip(raw_tau, 1e-5, 0.50)

    # Prefix sums
    pref_idio = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(1.0 + r_idio, 0.1)))])
    pref_tr = np.concatenate([[0.0], np.cumsum(tr)])
    pref_park = np.concatenate([[0.0], np.cumsum(park)])
    pref_gk = np.concatenate([[0.0], np.cumsum(gk)])
    pref_clv = np.concatenate([[0.0], np.cumsum(clv)])
    pref_ami = np.concatenate([[0.0], np.cumsum(np.abs(ret) / np.maximum(dv, 1.0))])
    pref_dv = np.concatenate([[0.0], np.cumsum(dv)])
    pref_v = np.concatenate([[0.0], np.cumsum(v)])
    sgn = np.zeros(n, dtype=np.float64)
    sgn[1:] = np.where(c[1:] > c[:-1], 1.0, np.where(c[1:] < c[:-1], -1.0, 0.0))
    pref_obv = np.concatenate([[0.0], np.cumsum(sgn * v)])

    start_t = max(60, n - max(1, eval_tail))
    cap_spike_t = -1
    cap_spike_low = 0.0
    for t in range(60, start_t):
        if ret[t] < 0.0 and v[t] > 2.5 * med_v60[t]:
            cap_spike_t = t
            cap_spike_low = float(l[t])

    avwap_bot_126_prev = np.nan
    avwap_bot_252_prev = np.nan

    for t in range(start_t, n):
        if ret[t] < 0.0 and v[t] > 2.5 * med_v60[t]:
            cap_spike_t = t
            cap_spike_low = float(l[t])

        c_t = float(c[t])
        # 1. CGO (60, 126, 252, 504)
        max_k = min(t, 504)
        idx_arr = np.arange(t - 1, t - max_k - 1, -1)
        tau_seg = tau[idx_arr]
        rem_arr = np.cumprod(np.concatenate([[1.0], 1.0 - tau_seg[:-1]]))
        wk = rem_arr * tau_seg
        pxk = tp[idx_arr]
        for k_lim, col_i, min_t in ((60, 0, 60), (126, 1, 126), (252, 2, 252), (504, 3, 252)):
            if t >= min_t and max_k >= 1:
                m = min(k_lim, max_k)
                ws = float(np.sum(wk[:m]))
                if ws > 1e-8:
                    out_mat[t, col_i] = (c_t - float(np.dot(wk[:m], pxk[:m])) / ws) / c_t
        if t >= 252 and np.isfinite(out_mat[t, 0]) and np.isfinite(out_mat[t, 2]):
            out_mat[t, 4] = out_mat[t, 0] - out_mat[t, 2]

        # 2. 252d Volume Profile & High/Low Anchors
        if t >= 252:
            s252 = t - 251
            p_min = float(np.min(l[s252 : t + 1]))
            p_max = float(np.max(h[s252 : t + 1]))
            hi_idx_252 = s252 + int(np.argmax(h[s252 : t + 1]))
            lo_idx_252 = s252 + int(np.argmin(l[s252 : t + 1]))
            span = max(p_max - p_min, 1e-8)
            tp_seg = tp[s252 : t + 1]
            dv_seg = dv[s252 : t + 1]
            b_idx = np.clip(((tp_seg - p_min) / span * 39.999).astype(np.int64), 0, 39)
            bins = np.bincount(b_idx, weights=dv_seg, minlength=40)
            tot_dv_252 = float(np.sum(dv_seg))
            above_dv_252 = float(np.sum(dv_seg[tp_seg > c_t]))
            poc_b = int(np.argmax(bins))
            poc_px = p_min + (poc_b + 0.5) * (span / 40.0)
            out_mat[t, 5] = (c_t - poc_px) / c_t
            out_mat[t, 6] = above_dv_252 / max(tot_dv_252, 1.0)
            out_mat[t, 7] = float(bins[poc_b]) / max(tot_dv_252, 1.0)

            av_p = (pref_dv[t + 1] - pref_dv[hi_idx_252]) / max(pref_v[t + 1] - pref_v[hi_idx_252], 1.0)
            out_mat[t, 9] = (c_t - av_p) / max(av_p, 1e-8)
            out_mat[t, 10] = math.log1p(float(t - hi_idx_252))

            av_b = (pref_dv[t + 1] - pref_dv[lo_idx_252]) / max(pref_v[t + 1] - pref_v[lo_idx_252], 1.0)
            out_mat[t, 30] = (c_t - av_b) / max(av_b, 1e-8)
            if not math.isnan(avwap_bot_252_prev):
                out_mat[t, 32] = av_b / max(avwap_bot_252_prev, 1e-8) - 1.0
            avwap_bot_252_prev = av_b
            out_mat[t, 33] = math.log1p(float(t - lo_idx_252))

        # 3. 126d Peak/Bottom AVWAP + Rejections
        if t >= 126:
            s126 = t - 125
            hi_idx_126 = s126 + int(np.argmax(h[s126 : t + 1]))
            hi_val_126 = float(h[hi_idx_126])
            lo_idx_126 = s126 + int(np.argmin(l[s126 : t + 1]))
            av_p126 = (pref_dv[t + 1] - pref_dv[hi_idx_126]) / max(pref_v[t + 1] - pref_v[hi_idx_126], 1.0)
            out_mat[t, 8] = (c_t - av_p126) / max(av_p126, 1e-8)

            av_b126 = (pref_dv[t + 1] - pref_dv[lo_idx_126]) / max(pref_v[t + 1] - pref_v[lo_idx_126], 1.0)
            out_mat[t, 29] = (c_t - av_b126) / max(av_b126, 1e-8)
            if not math.isnan(avwap_bot_126_prev):
                out_mat[t, 31] = av_b126 / max(avwap_bot_126_prev, 1e-8) - 1.0
            avwap_bot_126_prev = av_b126

            h60 = h[t - 59 : t + 1]
            l60 = l[t - 59 : t + 1]
            c60 = c[t - 59 : t + 1]
            o60 = o[t - 59 : t + 1]
            rng60 = np.maximum(h60 - l60, 1e-8)
            near_hi = (h60 >= 0.98 * hi_val_126) & (c60 < h60 - 0.5 * rng60)
            out_mat[t, 11] = float(np.sum(near_hi[-20:]))
            out_mat[t, 12] = float(np.sum(near_hi))
            u_wick20 = (h60[-20:] - np.maximum(o60[-20:], c60[-20:])) / rng60[-20:]
            out_mat[t, 13] = float(np.mean(np.where(h60[-20:] >= 0.98 * hi_val_126, u_wick20, 0.0)))

        # 4. Drawdown & Drawdown Z-score
        for w_idx, win in enumerate((60, 126, 252)):
            if t >= win:
                sw = t - win + 1
                run_mx = np.maximum.accumulate(h[sw : t + 1])
                dk = c[sw : t + 1] / np.maximum(run_mx, 1e-8) - 1.0
                dd_cur = float(dk[-1])
                out_mat[t, 14 + w_idx] = dd_cur
                m_d = float(np.mean(dk))
                sd_d = math.sqrt(max(float(np.mean(dk * dk)) - m_d * m_d, 1e-8))
                out_mat[t, 17 + w_idx] = (dd_cur - m_d) / sd_d

        # 5. Capitulation & Absorption
        out_mat[t, 20] = v[t] / med_v60[t]
        out_mat[t, 21] = math.log1p(float(t - cap_spike_t)) if cap_spike_t >= 0 else math.log1p(252.0)
        if t >= 60:
            r60 = ret[t - 59 : t + 1]
            v60 = v[t - 59 : t + 1]
            mv60 = med_v60[t - 59 : t + 1]
            mask = (r60 < 0.0) & (v60 > 2.5 * mv60)
            out_mat[t, 22] = float(np.sum((-r60[mask]) * (v60[mask] / mv60[mask])))

        atr10 = (pref_tr[t + 1] - pref_tr[t - 9]) / 10.0
        atr40 = (pref_tr[t + 1] - pref_tr[t - 39]) / 40.0
        out_mat[t, 23] = atr10 / max(atr40, 1e-8)
        pk10 = math.sqrt(max((pref_park[t + 1] - pref_park[t - 9]) / 10.0, 0.0) * 252.0)
        pk40 = math.sqrt(max((pref_park[t + 1] - pref_park[t - 39]) / 40.0, 0.0) * 252.0)
        out_mat[t, 24] = pk10 / max(pk40, 1e-6)
        clv10 = (pref_clv[t + 1] - pref_clv[t - 9]) / 10.0
        clv40 = (pref_clv[t + 1] - pref_clv[t - 39]) / 40.0
        out_mat[t, 25] = clv10
        out_mat[t, 26] = clv10 - clv40
        obv_chg_20 = (pref_obv[t + 1] - pref_obv[t - 19]) / max(20.0 * med_v60[t], 1.0)
        out_mat[t, 27] = obv_chg_20 - (c_t / max(float(c[t - 20]), 1e-8) - 1.0)
        if cap_spike_t >= 0 and (t - cap_spike_t) <= 40 and cap_spike_low > 0.0:
            out_mat[t, 28] = 1.0 if c_t >= cap_spike_low else -1.0

        # 6. Trend, Liquidity & Quality Controls
        out_mat[t, 34] = math.exp(pref_idio[t + 1] - pref_idio[t - 19]) - 1.0
        out_mat[t, 35] = math.exp(pref_idio[t + 1] - pref_idio[t - 59]) - 1.0
        if t >= 126:
            out_mat[t, 36] = math.exp(pref_idio[t + 1] - pref_idio[t - 125]) - 1.0
        if t >= 252:
            out_mat[t, 37] = math.exp(pref_idio[t - 19] - pref_idio[t - 251]) - 1.0

        ami20 = (pref_ami[t + 1] - pref_ami[t - 19]) / 20.0
        out_mat[t, 38] = math.log1p(1e6 * ami20)
        out_mat[t, 39] = math.sqrt(max((pref_gk[t + 1] - pref_gk[t - 19]) / 20.0, 0.0) * 252.0)
        out_mat[t, 40] = math.sqrt(max((pref_gk[t + 1] - pref_gk[t - 59]) / 60.0, 0.0) * 252.0)
        out_mat[t, 41] = math.log1p(max(float(adv20[t]), 0.0))
        if not math.isnan(float(dil252[t])):
            out_mat[t, 42] = min(max(float(dil252[t]), -0.5), 2.0)
        out_mat[t, 43] = beta_m[t]
        out_mat[t, 44] = beta_s[t]

    return is_ma_pinned, adv20, dil252, out_mat


def standardize_sector_features(df: pd.DataFrame, feature_names: list[str] | None = None) -> pd.DataFrame:
    """Cross-sectional (date, gics_sector) 1%/99% winsorized z-score and rank standardization."""
    feats = feature_names or BASE_FEATURE_NAMES
    out = df.copy()
    sec_counts = out.groupby(["date", "gics_sector"])["symbol"].transform("count")
    out["_norm_grp"] = np.where(sec_counts >= 5, out["gics_sector"].astype(str), "__MKT__")
    grp_cols = ["date", "_norm_grp"]

    new_cols: dict[str, np.ndarray] = {}
    for fn in feats:
        if fn not in out.columns:
            continue
        s = pd.to_numeric(out[fn], errors="coerce").replace([np.inf, -np.inf], np.nan)
        cnt = s.groupby([out[c] for c in grp_cols]).transform("count")
        rnk = s.groupby([out[c] for c in grp_cols]).rank(method="average")
        new_cols[f"{fn}_srank"] = (rnk / (cnt + 1.0)).fillna(0.5).to_numpy(dtype=np.float32)

        q01 = s.groupby([out[c] for c in grp_cols]).transform(lambda x: x.quantile(0.01))
        q99 = s.groupby([out[c] for c in grp_cols]).transform(lambda x: x.quantile(0.99))
        w = s.clip(lower=q01, upper=q99)
        mu = w.groupby([out[c] for c in grp_cols]).transform("mean")
        sd = w.groupby([out[c] for c in grp_cols]).transform("std").clip(lower=1e-6)
        new_cols[f"{fn}_sz"] = ((w - mu) / sd).clip(-4.0, 4.0).fillna(0.0).to_numpy(dtype=np.float32)

    out = out.drop(columns=["_norm_grp"])
    return out.assign(**new_cols)


def _tk_weights(n: int, gamma: float, delta: float) -> tuple[np.ndarray, np.ndarray]:
    p = np.arange(1, n + 1, dtype=np.float64) / float(n)
    w_pos = (p ** gamma) / (((p ** gamma) + ((1.0 - p) ** gamma)) ** (1.0 / gamma))
    w_neg = (p ** delta) / (((p ** delta) + ((1.0 - p) ** delta)) ** (1.0 / delta))
    wp = np.empty(n, dtype=np.float64)
    wn = np.empty(n, dtype=np.float64)
    wp[0] = w_pos[0]
    wn[0] = w_neg[0]
    if n > 1:
        wp[1:] = np.diff(w_pos)
        wn[1:] = np.diff(w_neg)
    return wp, wn


def _compute_tk_series(
    r1: np.ndarray,
    sym_starts: np.ndarray,
    sym_ends: np.ndarray,
    win: int,
    min_p: int = 20,
    eval_tail: int = 30,
) -> np.ndarray:
    n = len(r1)
    out = np.full(n, np.nan, dtype=np.float32)
    alpha = 0.88
    lam = 2.25
    wp_full, wn_full = _tk_weights(win, 0.61, 0.69)

    for st, en in zip(sym_starts, sym_ends):
        t_begin = max(int(st), int(en) - max(1, eval_tail))
        for i in range(t_begin, int(en)):
            lo = max(int(st), i - win + 1)
            if i - lo + 1 < min_p:
                continue
            vals = r1[lo : i + 1]
            valid = vals[np.isfinite(vals)]
            m = len(valid)
            if m < min_p:
                continue
            sv = np.sort(valid)
            wp, wn = (wp_full, wn_full) if m == win else _tk_weights(m, 0.61, 0.69)
            pos_mask = sv >= 0.0
            score = 0.0
            if pos_mask.any():
                pos_idx = np.nonzero(pos_mask)[0]
                score += float(np.sum((sv[pos_idx] ** alpha) * wp[m - 1 - pos_idx]))
            neg_mask = ~pos_mask
            if neg_mask.any():
                neg_idx = np.nonzero(neg_mask)[0]
                score += float(np.sum((-lam * ((-sv[neg_idx]) ** alpha)) * wn[neg_idx]))
            out[i] = np.float32(score)
    return out


def enrich_panel_features(
    df_raw: pd.DataFrame,
    finra_df: pd.DataFrame | None = None,
    eval_tail: int = 30,
) -> pd.DataFrame:
    """Point-in-time feature enrichment: causal TK_60/126, FINRA RegSHO, sector breadth & interactions."""
    df = df_raw.sort_values(["symbol", "date"]).reset_index(drop=True)

    prev_close = df.groupby("symbol")["close_raw"].shift(1)
    r1_raw = df["close_raw"] / prev_close - 1.0
    prev_dd = df.groupby("symbol")["dd_252d"].shift(1)
    r1_dd = (1.0 + df["dd_252d"]) / (1.0 + prev_dd) - 1.0
    use_dd = ((r1_raw < -0.30) | (r1_raw > 0.65)) & (r1_dd.abs() < 0.20)
    r1_clean = np.where(use_dd, r1_dd, r1_raw).clip(-0.50, 0.50).astype(np.float64)

    syms_np = df["symbol"].to_numpy()
    _, start_idx = np.unique(syms_np, return_index=True)
    sym_starts = np.sort(start_idx).astype(np.int64)
    sym_ends = np.empty_like(sym_starts)
    sym_ends[:-1] = sym_starts[1:]
    sym_ends[-1] = len(r1_clean)

    df["tk_60d_raw"] = _compute_tk_series(r1_clean, sym_starts, sym_ends, 60, 20, eval_tail=eval_tail)
    df["tk_126d_raw"] = _compute_tk_series(r1_clean, sym_starts, sym_ends, 126, 20, eval_tail=eval_tail)

    if finra_df is not None and len(finra_df) > 0:
        fc = finra_df[["symbol", "date", "short_vol", "total_vol"]].copy()
        fc["_sr_daily"] = (fc["short_vol"] / fc["total_vol"].clip(lower=1.0)).clip(0.0, 1.0).astype(np.float32)
        df = df.merge(fc[["symbol", "date", "_sr_daily"]], on=["symbol", "date"], how="left")
    else:
        df["_sr_daily"] = np.nan

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    g_sym = df.groupby("symbol")["_sr_daily"]
    df["sr_5d_raw"] = g_sym.transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["sr_20d_raw"] = g_sym.transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["sr_60d_raw"] = g_sym.transform(lambda s: s.rolling(60, min_periods=10).mean())
    sr_std_60 = g_sym.transform(lambda s: s.rolling(60, min_periods=10).std()).clip(lower=0.02)
    df["abn_sr_5_60_raw"] = (df["sr_5d_raw"] - df["sr_60d_raw"]) / sr_std_60
    df["abn_sr_20_60_raw"] = (df["sr_20d_raw"] - df["sr_60d_raw"]) / sr_std_60
    df = df.drop(columns=["_sr_daily"])

    # Sector breadth & behavioral interactions
    dist_av = pd.to_numeric(df["dist_avwap_peak_126d_sz"], errors="coerce").fillna(0.0)
    dd_z126 = pd.to_numeric(df["dd_zscore_126d_sz"], errors="coerce").fillna(0.0)
    cgo126 = pd.to_numeric(df["cgo_126d_sz"], errors="coerce").fillna(0.0)
    gk20 = pd.to_numeric(df["gk_vol_20d_sz"], errors="coerce").fillna(0.0)
    cap60 = pd.to_numeric(df["cap_spike_intensity_60d_sz"], errors="coerce").fillna(0.0)

    df["_below_av"] = (dist_av < 0.0).astype(np.float32)
    df["sec_frac_below_avwap_126d"] = df.groupby(["date", "gics_sector"])["_below_av"].transform("mean")
    df["sec_med_cgo_252d"] = df.groupby(["date", "gics_sector"])["cgo_252d"].transform("median")
    df = df.drop(columns=["_below_av"])

    df["rel_exh_avwap_raw"] = dd_z126 * (1.0 - df["sec_frac_below_avwap_126d"])
    df["rel_cgo_vs_sec_raw"] = df["cgo_252d"] - df["sec_med_cgo_252d"]
    df["inter_cgo_vol_raw"] = cgo126 * gk20
    df["inter_cgo_dd_raw"] = cgo126 * dd_z126
    df["inter_cgo_cap_raw"] = cgo126 * cap60

    raw_new = [
        ("tk_60d_raw", "tk_60d"),
        ("tk_126d_raw", "tk_126d"),
        ("sr_5d_raw", "sr_5d"),
        ("sr_20d_raw", "sr_20d"),
        ("sr_60d_raw", "sr_60d"),
        ("abn_sr_5_60_raw", "abn_sr_5_60"),
        ("abn_sr_20_60_raw", "abn_sr_20_60"),
        ("rel_exh_avwap_raw", "rel_exh_avwap"),
        ("rel_cgo_vs_sec_raw", "rel_cgo_vs_sec"),
        ("inter_cgo_vol_raw", "inter_cgo_vol"),
        ("inter_cgo_dd_raw", "inter_cgo_dd"),
        ("inter_cgo_cap_raw", "inter_cgo_cap"),
    ]

    sec_grp = [df["date"], df["gics_sector"]]
    for raw_c, base_c in raw_new:
        s = pd.to_numeric(df[raw_c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mu = s.groupby(sec_grp).transform("mean")
        sd = s.groupby(sec_grp).transform("std").clip(lower=1e-6)
        df[f"{base_c}_sz"] = ((s - mu) / sd).clip(-4.0, 4.0).fillna(0.0).astype(np.float32)
        cnt = s.groupby(sec_grp).transform("count")
        rnk = s.groupby(sec_grp).rank(method="average")
        df[f"{base_c}_srank"] = (rnk / (cnt + 1.0)).fillna(0.5).astype(np.float32)
    df = df.drop(columns=[r[0] for r in raw_new])

    i_tk = cgo126 * df["tk_126d_sz"]
    i_sr_cgo = df["abn_sr_20_60_sz"] * (-cgo126)
    for ser, sz_name, sr_name in [
        (i_tk, "inter_cgo_tk_sz", "inter_cgo_tk_srank"),
        (i_sr_cgo, "div_sr_cgo_sz", "div_sr_cgo_srank"),
    ]:
        mu = ser.groupby(sec_grp).transform("mean")
        sd = ser.groupby(sec_grp).transform("std").clip(lower=1e-6)
        df[sz_name] = ((ser - mu) / sd).clip(-4.0, 4.0).fillna(0.0).astype(np.float32)
        cnt = ser.groupby(sec_grp).transform("count")
        rnk = ser.groupby(sec_grp).rank(method="average")
        df[sr_name] = (rnk / (cnt + 1.0)).fillna(0.5).astype(np.float32)

    return df


def prepare_inference_panel(
    live_quotes: dict[str, float] | None = None,
    ohlcv_bars: pd.DataFrame | None = None,
    finra_df: pd.DataFrame | None = None,
    target_date: date | None = None,
) -> pd.DataFrame:
    """Assemble rolling feature panel from warm_history + sample/live bars for model inference."""
    feat_cfg = load_feature_config()
    base_cfg = load_base_config()
    all_req_feats = list(dict.fromkeys(feat_cfg["selected_features"] + base_cfg["screened_features"]))

    trad_uni = pd.read_parquet(TRADABLE_UNIVERSE_PATH)[["symbol", "is_questrade_elig"]].drop_duplicates("symbol")

    if ohlcv_bars is not None and len(ohlcv_bars) > 0:
        # Full OHLCV path: compute base features from rolling bars, standardize, and enrich
        meta = pd.read_parquet(UNIVERSE_META_PATH)[["symbol", "gics_sector", "sector_etf", "is_delisted"]]
        bars = ohlcv_bars.merge(meta, on="symbol", how="inner").sort_values(["symbol", "date"]).reset_index(drop=True)
        # Expect columns: symbol, date, open_adj, high_adj, low_adj, close_adj, close_raw, volume, dollar_vol, r_spy, r_sec_ex
        frames = []
        for sym, grp in bars.groupby("symbol", sort=False):
            n = len(grp)
            if n < 60:
                continue
            sh = grp["shares_split_adj"].to_numpy(dtype=np.float64) if "shares_split_adj" in grp.columns else np.full(n, -1.0)
            r_spy = grp["r_spy"].to_numpy(dtype=np.float64) if "r_spy" in grp.columns else np.zeros(n)
            r_sec = grp["r_sec_ex"].to_numpy(dtype=np.float64) if "r_sec_ex" in grp.columns else np.zeros(n)
            pinned, adv20, dil252, mat = _compute_ticker_base_features(
                grp["open_adj"].to_numpy(dtype=np.float64),
                grp["high_adj"].to_numpy(dtype=np.float64),
                grp["low_adj"].to_numpy(dtype=np.float64),
                grp["close_adj"].to_numpy(dtype=np.float64),
                grp["volume"].to_numpy(dtype=np.float64),
                grp["dollar_vol"].to_numpy(dtype=np.float64),
                sh, r_spy, r_sec, eval_tail=30,
            )
            sub = grp[["symbol", "date", "gics_sector", "sector_etf", "is_delisted", "close_raw"]].copy()
            sub["is_ma_pinned"] = pinned
            sub["adv_dollar_20d"] = adv20
            sub["dilution_252d_raw"] = dil252
            for j, fn in enumerate(BASE_FEATURE_NAMES):
                sub[fn] = mat[:, j]
            sub["pass_tradability"] = (
                (sub["close_raw"] >= 5.0)
                & (sub["adv_dollar_20d"] >= 10_000_000.0)
                & ((sub["dilution_252d_raw"] < 0.25) | sub["dilution_252d_raw"].isna())
            ).fillna(False)
            sub["is_eligible_entry"] = sub["pass_tradability"] & (~sub["is_ma_pinned"])
            frames.append(sub.tail(30))
        df_base = pd.concat(frames, ignore_index=True)
        df_norm = standardize_sector_features(df_base[df_base["pass_tradability"] & (~df_base["is_ma_pinned"])].copy())
        df_enr = enrich_panel_features(df_norm, finra_df=finra_df, eval_tail=30)
    else:
        import pyarrow.parquet as pq

        # Use sample_feature_panel + warm_history tail for full 41 + 36 feature coverage
        warm_schema_cols = pq.read_schema(WARM_HISTORY_PATH).names
        warm_cols_set = set(warm_schema_cols)
        if SAMPLE_PANEL_PATH.exists():
            sample_schema_cols = pq.read_schema(SAMPLE_PANEL_PATH).names
            keep_set = set(all_req_feats) | {
                "symbol", "date", "gics_sector", "sector_etf", "is_delisted", "is_eligible_entry",
                "close_raw", "adv_dollar_20d", "gk_vol_20d", "beta_mkt_126d", "beta_sec_126d",
                "dd_252d", "cgo_252d", "is_questrade_elig",
            }
            common_cols = [c for c in sample_schema_cols if c in warm_cols_set or c in keep_set]
            df_enr = pd.read_parquet(SAMPLE_PANEL_PATH, columns=common_cols)
        else:
            df_enr = pd.DataFrame()

        if len(df_enr) > 0:
            # Prepend trailing 20 warm_history dates before sample.date.min() so GRU has >=20-day sequence context
            min_s_dt = df_enr["date"].min()
            min_s_date = min_s_dt.date() if hasattr(min_s_dt, "date") else min_s_dt
            warm_dates_all = pq.read_table(WARM_HISTORY_PATH, columns=["date"]).column("date").to_pylist()
            last_dates = sorted({d for d in warm_dates_all if d < min_s_date})[-20:]
            if last_dates:
                warm_read_cols = [c for c in common_cols if c in warm_cols_set]
                warm_tail = pd.read_parquet(
                    WARM_HISTORY_PATH,
                    columns=warm_read_cols,
                    filters=[("date", "in", last_dates)],
                )
                for c in common_cols:
                    if c not in warm_tail.columns:
                        warm_tail[c] = 0.0 if (c.endswith("_sz") or c.endswith("_srank")) else np.nan
                df_enr = pd.concat([warm_tail[common_cols], df_enr], ignore_index=True)
        else:
            df_enr = pd.read_parquet(WARM_HISTORY_PATH)

        df_enr = df_enr.sort_values(["symbol", "date"]).reset_index(drop=True)
        anchor_dt = target_date or date.today()
        max_dt = df_enr["date"].max()
        if pd.notna(max_dt):
            base_dt = max_dt.date() if hasattr(max_dt, "date") else date.fromisoformat(str(max_dt)[:10])
            delta_days = (anchor_dt - base_dt).days
            if delta_days != 0:
                df_enr["date"] = (pd.to_datetime(df_enr["date"]) + pd.Timedelta(days=delta_days)).dt.date

        if live_quotes:
            max_dt = df_enr["date"].max()
            mask_latest = df_enr["date"] == max_dt
            df_enr["close_raw"] = df_enr["close_raw"].astype(np.float64)
            mapped = df_enr.loc[mask_latest, "symbol"].map(live_quotes)
            df_enr.loc[mask_latest, "close_raw"] = mapped.fillna(df_enr.loc[mask_latest, "close_raw"])

    df_enr = df_enr.drop(columns=["is_questrade_elig"], errors="ignore").merge(trad_uni, on="symbol", how="left")
    df_enr["is_questrade_elig"] = df_enr["is_questrade_elig"].fillna(False).astype(bool)
    df_enr["is_eligible_entry"] = df_enr["is_eligible_entry"].fillna(False).astype(bool)

    for col in all_req_feats:
        if col not in df_enr.columns:
            df_enr[col] = 0.5 if col.endswith("_srank") else 0.0
        else:
            s = pd.to_numeric(df_enr[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            df_enr[col] = s.fillna(0.5 if col.endswith("_srank") else 0.0).astype(np.float32)

    return df_enr
