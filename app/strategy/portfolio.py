"""16-tranche portfolio aggregation, conviction gating, N_max=20 & 5% cap consolidation."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from app.strategy.config import CASH_ETF


def consolidate_portfolio_weights(
    combined_usd_by_sym: dict[str, float],
    latest_scores: dict[str, float],
    nav_usd: float,
    n_max: int = 20,
    max_stock_w: float = 0.05,
) -> tuple[dict[str, float], float, list[str]]:
    """Enforce N_max=20 cap, 5% single-stock cap, and re-normalize to post-conviction equity allocation."""
    if nav_usd <= 0.0 or not combined_usd_by_sym:
        return {}, max(0.0, float(nav_usd)), []

    raw_w = {s: float(u) / nav_usd for s, u in combined_usd_by_sym.items() if u > 0.0}
    if not raw_w:
        return {}, float(nav_usd), []

    target_eq_w = min(1.0, sum(raw_w.values()))
    ranked = sorted(raw_w.keys(), key=lambda s: (-raw_w[s], -latest_scores.get(s, -99.0), s))
    survivors = ranked[:n_max]
    evicted = ranked[n_max:]

    eff_eq_w = min(target_eq_w, len(survivors) * max_stock_w)
    capped: dict[str, float] = {}
    uncapped = {s: raw_w[s] for s in survivors}

    while uncapped:
        rem_budget = max(0.0, eff_eq_w - sum(capped.values()))
        tot_u = sum(uncapped.values())
        if tot_u <= 1e-12 or rem_budget <= 1e-12:
            for s in uncapped:
                capped[s] = 0.0
            uncapped.clear()
            break
        scale = rem_budget / tot_u
        over = [s for s, w in uncapped.items() if w * scale > max_stock_w + 1e-12]
        if not over:
            for s, w in uncapped.items():
                capped[s] = w * scale
            uncapped.clear()
            break
        for s in over:
            capped[s] = max_stock_w
            uncapped.pop(s)

    final_usd = {s: w * nav_usd for s, w in capped.items() if w > 0.0}
    sgov_usd = max(0.0, nav_usd - sum(final_usd.values()))
    return final_usd, sgov_usd, evicted


def compute_rebalance_plan(
    scores_df: pd.DataFrame,
    tradable_uni_df: pd.DataFrame,
    cfg: dict,
    active_tranches: list[dict],
    rebalance_count: int,
    nav_usd: float,
    current_positions_usd: dict[str, float] | None = None,
    current_shares: dict[str, float] | None = None,
    live_prices: dict[str, float] | None = None,
    min_order_usd: float | None = None,
) -> dict:
    """Compute next 16-tranche rebalance, consolidated top-20 targets, SGOV reserve, and order deltas."""
    k_tranches = int(cfg.get("k_tranches", 16))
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
    if sig_dt:
        df = df[df["date"].astype(str) == sig_dt].sort_values("ensemble_score", ascending=False).reset_index(drop=True)

    # Pre-rebalance holdings
    prev_tranches = [dict(tr) for tr in active_tranches]
    if current_positions_usd is not None:
        pre_sym_usd = {k: float(v) for k, v in current_positions_usd.items() if k != CASH_ETF and float(v) > 0.0}
        pre_sgov_usd = float(current_positions_usd.get(CASH_ETF, max(0.0, nav_usd - sum(pre_sym_usd.values()))))
    else:
        pre_sym_usd = {}
        for tr in prev_tranches:
            for p in tr.get("positions", []):
                pre_sym_usd[p["symbol"]] = pre_sym_usd.get(p["symbol"], 0.0) + float(p["usd"])
        pre_sgov_usd = max(0.0, nav_usd - sum(pre_sym_usd.values()))

    cur_shares_map = {k: float(v) for k, v in (current_shares or {}).items()}

    next_tranches = [
        {
            "rebalance_idx": int(tr.get("rebalance_idx", idx)),
            "signal_date": str(tr.get("signal_date", "")),
            "positions": [dict(p) for p in tr.get("positions", [])],
            "sgov_usd": float(tr.get("sgov_usd", 0.0)),
        }
        for idx, tr in enumerate(prev_tranches)
    ]
    if len(next_tranches) >= k_tranches:
        next_tranches.pop(0)

    tranche_budget = nav_usd / float(k_tranches)

    syms = df["symbol"].astype(str).tolist()
    secs = df["gics_sector"].astype(str).tolist()
    sc = df["ensemble_score"].to_numpy(dtype=np.float64)
    sc_mean = float(np.nanmean(sc)) if len(sc) else 0.0
    sc_std = max(float(np.nanstd(sc)), 1e-6) if len(sc) else 1.0
    sc_z = np.nan_to_num((sc - sc_mean) / sc_std, nan=0.0)
    closes = df["close_raw"].to_numpy(dtype=np.float64)
    vols_raw = df["gk_vol_20d"].to_numpy(dtype=np.float64) if "gk_vol_20d" in df.columns else np.full(len(df), 0.25)
    vols = np.clip(np.nan_to_num(vols_raw, nan=0.25), 0.10, 2.0)

    px_lookup = {syms[i]: float(closes[i]) for i in range(len(syms))}
    if live_prices:
        for s, px in live_prices.items():
            if px > 0:
                px_lookup[s] = float(px)
    sgov_px = float((live_prices or {}).get(CASH_ETF, 100.50)) or 100.50
    px_lookup[CASH_ETF] = sgov_px

    sec_lookup = {syms[i]: secs[i] for i in range(len(syms))}
    score_lookup = {syms[i]: float(sc[i]) for i in range(len(syms))}
    z_lookup = {syms[i]: float(sc_z[i]) for i in range(len(syms))}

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

    new_tranche_positions = []
    eq_alloc = 0.0
    if chosen and tranche_budget >= min_adj:
        eq_frac = len(chosen) / float(n_max)
        if weight_mode == "Score_InvVol":
            rw = np.array([max(sc_z[i], 0.25) / vols[i] for i in chosen], dtype=np.float64)
        else:
            rw = np.array([max(sc_z[i], 0.25) for i in chosen], dtype=np.float64)
        rw /= rw.sum()
        for p_i, i in enumerate(chosen):
            alloc_i = float(tranche_budget * eq_frac * rw[p_i])
            if alloc_i >= min_adj:
                new_tranche_positions.append({
                    "symbol": syms[i],
                    "sector": secs[i],
                    "usd": round(alloc_i, 4),
                })
                eq_alloc += alloc_i

    tranche_sgov = max(0.0, tranche_budget - eq_alloc)
    next_tranches.append({
        "rebalance_idx": rebalance_count,
        "signal_date": sig_dt,
        "positions": new_tranche_positions,
        "sgov_usd": round(tranche_sgov, 4),
    })

    combined_usd: dict[str, float] = {}
    for tr in next_tranches:
        for p in tr.get("positions", []):
            combined_usd[p["symbol"]] = combined_usd.get(p["symbol"], 0.0) + float(p["usd"])
            if p["symbol"] not in sec_lookup and "sector" in p:
                sec_lookup[p["symbol"]] = str(p["sector"])

    target_sym_usd, target_sgov_usd, evicted_syms = consolidate_portfolio_weights(
        combined_usd_by_sym=combined_usd,
        latest_scores=score_lookup,
        nav_usd=nav_usd,
        n_max=n_max,
        max_stock_w=max_stock_w,
    )

    evicted_set = set(evicted_syms)
    if evicted_set:
        for tr in next_tranches:
            tr["positions"] = [p for p in tr.get("positions", []) if p["symbol"] not in evicted_set]

    # Build actionable orders
    orders: list[dict] = []
    all_eq_syms = sorted(set(pre_sym_usd.keys()) | set(target_sym_usd.keys()))
    delta_by_sym: dict[str, dict] = {}
    for sym in all_eq_syms:
        cur_u = pre_sym_usd.get(sym, 0.0)
        tgt_u = target_sym_usd.get(sym, 0.0)
        delta = tgt_u - cur_u
        px = px_lookup.get(sym, 0.0)
        if tgt_u == 0.0 and cur_u >= 0.01:
            reason = "N_MAX_20_CONSOLIDATION_EXIT" if sym in evicted_set else "MATURED_TRANCHE_EXIT"
            od = {
                "signal_date": sig_dt,
                "symbol": sym,
                "action": "SELL",
                "usd_amount": round(cur_u, 2),
                "delta_usd": round(-cur_u, 2),
                "ref_close": round(px, 2),
                "est_shares": round(cur_u / px, 4) if px > 0 else 0.0,
                "reason": reason,
            }
            orders.append(od)
            delta_by_sym[sym] = od
        elif abs(delta) >= min_adj:
            action = "BUY" if delta > 0 else "SELL"
            reason = f"NEW_ENTRY_Z={z_lookup.get(sym, 0.0):+.2f}" if cur_u == 0.0 else "TRANCHE_REBALANCE"
            od = {
                "signal_date": sig_dt,
                "symbol": sym,
                "action": action,
                "usd_amount": round(abs(delta), 2),
                "delta_usd": round(delta, 2),
                "ref_close": round(px, 2),
                "est_shares": round(abs(delta) / px, 4) if px > 0 else 0.0,
                "reason": reason,
            }
            orders.append(od)
            delta_by_sym[sym] = od

    sgov_delta = target_sgov_usd - pre_sgov_usd
    if abs(sgov_delta) >= min_adj:
        sgov_od = {
            "signal_date": sig_dt,
            "symbol": CASH_ETF,
            "action": "BUY" if sgov_delta > 0 else "SELL",
            "usd_amount": round(abs(sgov_delta), 2),
            "delta_usd": round(sgov_delta, 2),
            "ref_close": round(sgov_px, 2),
            "est_shares": round(abs(sgov_delta) / sgov_px, 4),
            "reason": "CONVICTION_GATE_CASH_BUFFER",
        }
        orders.append(sgov_od)
        delta_by_sym[CASH_ETF] = sgov_od

    # Build target_allocations (Top 20 proposed equities + SGOV + any full exits)
    sorted_targets = sorted(
        target_sym_usd.keys(),
        key=lambda s: (-target_sym_usd[s], -score_lookup.get(s, -99.0), s),
    )
    top_candidates = list(sorted_targets)
    if len(top_candidates) < n_max:
        for s in syms:
            if s not in target_sym_usd:
                top_candidates.append(s)
            if len(top_candidates) >= n_max:
                break

    target_allocations: list[dict] = []
    for rank_idx, sym in enumerate(top_candidates[:n_max], start=1):
        tgt_u = target_sym_usd.get(sym, 0.0)
        cur_u = pre_sym_usd.get(sym, 0.0)
        px = px_lookup.get(sym, 0.0)
        cur_sh = cur_shares_map.get(sym, round(cur_u / px, 4) if px > 0 else 0.0)
        tgt_sh = round(tgt_u / px, 4) if px > 0 else 0.0
        delta_u = round(tgt_u - cur_u, 2)
        od = delta_by_sym.get(sym)
        target_allocations.append({
            "rank": rank_idx,
            "symbol": sym,
            "sector": sec_lookup.get(sym, "Unknown"),
            "is_cash_etf": False,
            "ensemble_score": round(score_lookup.get(sym, 0.0), 4),
            "z_score": round(z_lookup.get(sym, 0.0), 4),
            "target_weight": round(tgt_u / nav_usd, 6) if nav_usd > 0 else 0.0,
            "target_usd": round(tgt_u, 2),
            "target_shares": tgt_sh,
            "current_usd": round(cur_u, 2),
            "current_shares": round(cur_sh, 4),
            "ref_price": round(px, 2),
            "delta_usd": delta_u,
            "delta_shares": round(abs(delta_u) / px, 4) if px > 0 else 0.0,
            "action": od["action"] if od else "HOLD",
            "reason": od["reason"] if od else ("HOLD_WITHIN_THRESHOLD" if tgt_u > 0 else "CANDIDATE_WATCHLIST"),
        })

    # Add SGOV reserve row
    sgov_cur_sh = cur_shares_map.get(CASH_ETF, round(pre_sgov_usd / sgov_px, 4) if sgov_px > 0 else 0.0)
    sgov_od = delta_by_sym.get(CASH_ETF)
    target_allocations.append({
        "rank": n_max + 1,
        "symbol": CASH_ETF,
        "sector": "Cash Reserve ETF",
        "is_cash_etf": True,
        "ensemble_score": 0.0,
        "z_score": 0.0,
        "target_weight": round(target_sgov_usd / nav_usd, 6) if nav_usd > 0 else 1.0,
        "target_usd": round(target_sgov_usd, 2),
        "target_shares": round(target_sgov_usd / sgov_px, 4),
        "current_usd": round(pre_sgov_usd, 2),
        "current_shares": round(sgov_cur_sh, 4),
        "ref_price": round(sgov_px, 2),
        "delta_usd": round(sgov_delta, 2),
        "delta_shares": round(abs(sgov_delta) / sgov_px, 4),
        "action": sgov_od["action"] if sgov_od else "HOLD",
        "reason": sgov_od["reason"] if sgov_od else "CONVICTION_GATE_CASH_BUFFER",
    })

    # Include any full-exit SELL positions not in the Top 20
    top_set = {a["symbol"] for a in target_allocations}
    for sym, od in delta_by_sym.items():
        if sym not in top_set:
            cur_u = pre_sym_usd.get(sym, 0.0)
            px = px_lookup.get(sym, 0.0)
            target_allocations.append({
                "rank": 0,
                "symbol": sym,
                "sector": sec_lookup.get(sym, "Unknown"),
                "is_cash_etf": False,
                "ensemble_score": round(score_lookup.get(sym, 0.0), 4),
                "z_score": round(z_lookup.get(sym, 0.0), 4),
                "target_weight": 0.0,
                "target_usd": 0.0,
                "target_shares": 0.0,
                "current_usd": round(cur_u, 2),
                "current_shares": round(cur_shares_map.get(sym, cur_u / px if px > 0 else 0.0), 4),
                "ref_price": round(px, 2),
                "delta_usd": round(-cur_u, 2),
                "delta_shares": od["est_shares"],
                "action": "SELL",
                "reason": od["reason"],
            })

    eq_total_usd = sum(target_sym_usd.values())
    return {
        "signal_date": sig_dt,
        "nav_usd": round(nav_usd, 2),
        "conviction_equity_ratio": round(eq_total_usd / nav_usd, 6) if nav_usd > 0 else 0.0,
        "sgov_allocation_usd": round(target_sgov_usd, 2),
        "sgov_weight": round(target_sgov_usd / nav_usd, 6) if nav_usd > 0 else 1.0,
        "active_equity_count": len(target_sym_usd),
        "target_allocations": target_allocations,
        "orders": orders,
        "updated_tranches": next_tranches,
        "next_rebalance_count": rebalance_count + 1,
    }
