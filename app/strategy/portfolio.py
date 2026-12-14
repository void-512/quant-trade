"""16-slot dynamic capital allocation, conviction gating, N_max=20 & 5% cap sizing."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def compute_set_buy_plan(
    scores_df: pd.DataFrame,
    tradable_uni_df: pd.DataFrame,
    cfg: dict,
    nav_usd: float,
    set_budget_usd: float,
    open_lot_shares: dict[str, int] | None = None,
    live_prices: dict[str, float] | None = None,
    min_order_usd: float | None = None,
) -> dict:
    """Size a new TrancheSet's BUY suggestions from set_budget_usd and 5% portfolio cap."""
    n_max = int(cfg.get("n_max", 20))
    max_stock_w = float(cfg.get("max_stock_w", 0.05))
    min_adj = float(min_order_usd) if min_order_usd is not None else float(cfg.get("min_adj_usd", 2.50))
    tau_conv = float(cfg.get("tau_conv", 0.50))
    weight_mode = str(cfg.get("weight_mode", "Score_Equal"))

    uni_sub = tradable_uni_df[["symbol", "is_questrade_elig"]].drop_duplicates("symbol")
    df = scores_df.copy()
    if "is_questrade_elig" in df.columns:
        df = df.merge(uni_sub, on="symbol", how="left", suffixes=("", "_u"))
        df["is_q"] = df["is_questrade_elig"].fillna(df.get("is_questrade_elig_u")).fillna(False).astype(bool)
    else:
        df = df.merge(uni_sub, on="symbol", how="left")
        df["is_q"] = df["is_questrade_elig"].fillna(False).astype(bool)

    if live_prices:
        df["close_raw"] = df["symbol"].map(live_prices).fillna(df["close_raw"])

    df = df[
        df["is_q"]
        & df["is_eligible_entry"].fillna(False).astype(bool)
        & df["ensemble_score"].notna()
        & np.isfinite(df["ensemble_score"].to_numpy(dtype=np.float64, na_value=np.nan))
        & df["close_raw"].notna()
        & (df["close_raw"] >= 5.0)
    ].copy()

    sig_dt = str(df["date"].max()) if len(df) else date.today().isoformat()
    if sig_dt and len(df):
        df = df[df["date"].astype(str) == sig_dt].sort_values("ensemble_score", ascending=False).reset_index(drop=True)

    syms = df["symbol"].astype(str).tolist()
    secs = df["gics_sector"].astype(str).tolist()
    sc = df["ensemble_score"].to_numpy(dtype=np.float64)
    sc_mean = float(np.nanmean(sc)) if len(sc) else 0.0
    sc_std = max(float(np.nanstd(sc)), 1e-6) if len(sc) else 1.0
    sc_z = np.nan_to_num((sc - sc_mean) / sc_std, nan=0.0)
    closes = df["close_raw"].to_numpy(dtype=np.float64)
    vols_raw = df["gk_vol_20d"].to_numpy(dtype=np.float64) if "gk_vol_20d" in df.columns else np.full(len(df), 0.25)
    vols = np.clip(np.nan_to_num(vols_raw, nan=0.25), 0.10, 2.0)

    sec_cap = max(2, round(0.30 * n_max))
    sec_counts: dict[str, int] = {}
    chosen: list[int] = []
    for i in range(len(syms)):
        if len(chosen) >= n_max:
            break
        if sc_z[i] < tau_conv:
            continue
        sec = secs[i]
        if sec_counts.get(sec, 0) >= sec_cap:
            continue
        sec_counts[sec] = sec_counts.get(sec, 0) + 1
        chosen.append(i)

    eq_frac = len(chosen) / float(n_max) if n_max > 0 else 0.0
    existing_shares = open_lot_shares or {}
    buy_suggestions: list[dict] = []
    allocated_usd = 0.0

    if chosen and set_budget_usd >= min_adj and nav_usd > 0.0:
        if weight_mode == "Score_InvVol":
            rw = np.array([max(sc_z[i], 0.25) / vols[i] for i in chosen], dtype=np.float64)
        else:
            rw = np.array([max(sc_z[i], 0.25) for i in chosen], dtype=np.float64)
        rw /= rw.sum()

        for p_i, i in enumerate(chosen):
            sym = syms[i]
            latest_price = float(closes[i])
            if latest_price <= 0.0:
                continue
            existing_sym_usd = float(existing_shares.get(sym, 0)) * latest_price
            raw_sym_usd = float(set_budget_usd * eq_frac * rw[p_i])
            max_new_usd = max(0.0, max_stock_w * nav_usd - existing_sym_usd)
            new_sym_usd = min(raw_sym_usd, max_new_usd)
            target_shares = int(new_sym_usd // latest_price)
            target_usd = round(target_shares * latest_price, 2)
            if target_shares < 1 or target_usd < min_adj:
                continue

            allocated_usd += target_usd
            buy_suggestions.append({
                "symbol": sym,
                "sector": secs[i],
                "target_shares": target_shares,
                "ref_price": round(latest_price, 4),
                "target_usd": target_usd,
                "ensemble_score": round(float(sc[i]), 4),
                "z_score": round(float(sc_z[i]), 4),
            })

    return {
        "signal_date": sig_dt,
        "nav_usd": round(float(nav_usd), 2),
        "set_budget_usd": round(float(set_budget_usd), 2),
        "allocated_usd": round(allocated_usd, 2),
        "conviction_equity_ratio": round(eq_frac, 6),
        "selected_count": len(chosen),
        "buy_suggestions": buy_suggestions,
    }
