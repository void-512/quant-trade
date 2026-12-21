"""APScheduler jobs for hourly Questrade/market sync, execution matching, and strategy runs."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import desc, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import (
    CapitalSnapshot,
    DailySuggestion,
    Position,
    ProcessedExecution,
    SyncLog,
    Trade,
    TrancheLot,
    TrancheSet,
    async_session_factory,
    get_sector_map,
    get_setting,
    set_setting,
    utc_now,
)
from app.questrade_client import questrade_client
from app.strategy.config import CASH_ETF, load_strategy_config, load_strategy_limits
from app.trading_calendar import (
    NY_TZ,
    add_trading_days,
    current_et_now,
    next_strategy_run_at,
    parse_schedule_weekdays,
    resolve_valid_trading_date,
    should_run_strategy_on_date,
)


def _parse_iso_dt(raw: str | None) -> datetime:
    if not raw:
        return utc_now()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return _ensure_utc(dt)
    except ValueError:
        return utc_now()


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize a naive (SQLite-loaded) or timezone-aware datetime to UTC."""
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _holding_days(now: datetime, buy_in_at: datetime | None) -> int:
    """Compute non-negative holding days without failing on naive SQLite datetimes."""
    if buy_in_at is None:
        return 0
    return max(0, (_ensure_utc(now) - _ensure_utc(buy_in_at)).days)


async def expire_stale_buy_suggestions(
    session: AsyncSession,
    current_trading_date: date,
) -> tuple[int, int]:
    """Expire prior-day PENDING/PARTIAL BUY suggestions and close empty TrancheSets."""
    res = await session.execute(
        update(DailySuggestion)
        .where(
            DailySuggestion.side == "BUY",
            DailySuggestion.valid_for_date < current_trading_date,
            DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
        )
        .values(status="EXPIRED")
    )
    expired_buys = int(res.rowcount or 0)

    stale_sets = (
        await session.execute(
            select(TrancheSet).where(
                TrancheSet.status == "ACTIVE",
                TrancheSet.valid_for_date < current_trading_date,
            )
        )
    ).scalars().all()

    closed_sets = 0
    for ts in stale_sets:
        lot_cnt = (
            await session.execute(
                select(func.count(TrancheLot.id)).where(TrancheLot.tranche_set_id == ts.id)
            )
        ).scalar_one()
        if lot_cnt == 0:
            ts.status = "CLOSED"
            closed_sets += 1

    return expired_buys, closed_sets


async def refresh_matured_sell_suggestions(
    session: AsyncSession,
    current_trading_date: date,
    price_map: dict[str, float] | None = None,
) -> int:
    """Ensure every matured OPEN TrancheLot has an active SELL DailySuggestion for today."""
    if price_map is None:
        pos_rows = (
            await session.execute(select(Position).where(Position.status == "OPEN"))
        ).scalars().all()
        price_map = {
            p.symbol: float(p.current_price)
            for p in pos_rows
            if p.current_price and p.current_price > 0
        }

    matured_lots = (
        await session.execute(
            select(TrancheLot)
            .where(
                TrancheLot.status == "OPEN",
                TrancheLot.remaining_shares > 0,
                TrancheLot.target_sell_date <= current_trading_date,
            )
            .order_by(TrancheLot.target_sell_date.asc(), TrancheLot.id.asc())
        )
    ).scalars().all()

    for lot in matured_lots:
        ref_px = float(price_map.get(lot.symbol) or lot.entry_price)
        target_usd = round(lot.remaining_shares * ref_px, 2)
        existing = (
            await session.execute(
                select(DailySuggestion)
                .where(
                    DailySuggestion.lot_id == lot.id,
                    DailySuggestion.side == "SELL",
                    DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
                )
                .order_by(DailySuggestion.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()

        if existing is not None:
            if existing.valid_for_date < current_trading_date:
                existing.valid_for_date = current_trading_date
                existing.target_shares = lot.remaining_shares
                existing.filled_shares = 0
                existing.status = "PENDING"
            existing.ref_price = round(ref_px, 4)
            existing.target_usd = target_usd
        else:
            session.add(
                DailySuggestion(
                    tranche_set_id=lot.tranche_set_id,
                    lot_id=lot.id,
                    valid_for_date=current_trading_date,
                    side="SELL",
                    symbol=lot.symbol,
                    target_shares=lot.remaining_shares,
                    filled_shares=0,
                    ref_price=round(ref_px, 4),
                    target_usd=target_usd,
                    status="PENDING",
                )
            )

    closed_lot_ids = select(TrancheLot.id).where(TrancheLot.status == "CLOSED")
    await session.execute(
        update(DailySuggestion)
        .where(
            DailySuggestion.side == "SELL",
            DailySuggestion.lot_id.in_(closed_lot_ids),
            DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
        )
        .values(status="ACCEPTED")
    )

    return len(matured_lots)


async def process_questrade_executions(
    session: AsyncSession,
    qt_executions: list[dict],
) -> int:
    """Match new Questrade fills chronologically against DailySuggestions and TrancheLots."""
    if not qt_executions:
        return 0

    candidate_ids = {str(ex.get("id") or "").strip() for ex in qt_executions}
    candidate_ids.discard("")
    if not candidate_ids:
        return 0

    existing_ids = set(
        (
            await session.execute(
                select(ProcessedExecution.execution_id).where(
                    ProcessedExecution.execution_id.in_(candidate_ids)
                )
            )
        ).scalars().all()
    )

    parsed: list[tuple[datetime, str, str, str, int, float]] = []
    seen_batch: set[str] = set()
    for ex in qt_executions:
        ext_id = str(ex.get("id") or "").strip()
        if not ext_id or ext_id in existing_ids or ext_id in seen_batch:
            continue
        sym = str(ex.get("symbol") or "").strip().upper()
        raw_side = str(ex.get("side") or ex.get("action") or "").strip().upper()
        side = "BUY" if raw_side.startswith("BUY") else ("SELL" if raw_side.startswith("SELL") else "")
        qty = abs(int(round(float(ex.get("quantity") or 0))))
        price = float(ex.get("price") or 0.0)
        if not sym or not side or qty <= 0 or price <= 0.0:
            continue
        seen_batch.add(ext_id)
        parsed.append((_parse_iso_dt(ex.get("timestamp")), ext_id, sym, side, qty, price))

    parsed.sort(key=lambda item: (item[0], item[1]))
    h_star = int(load_strategy_config().get("h_star", 40))

    for executed_at, ext_id, sym, side, qty, price in parsed:
        exec_date = executed_at.astimezone(NY_TZ).date()
        matched_sugg_id: int | None = None

        if side == "BUY":
            sugg = (
                await session.execute(
                    select(DailySuggestion)
                    .where(
                        DailySuggestion.side == "BUY",
                        DailySuggestion.symbol == sym,
                        DailySuggestion.valid_for_date == exec_date,
                        DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
                        DailySuggestion.filled_shares < DailySuggestion.target_shares,
                    )
                    .order_by(DailySuggestion.id.asc())
                    .limit(1)
                )
            ).scalar_one_or_none()

            if sugg is not None and sugg.tranche_set_id is not None:
                accepted_qty = min(qty, sugg.target_shares - sugg.filled_shares)
                sugg.filled_shares += accepted_qty
                sugg.status = "ACCEPTED" if sugg.filled_shares >= sugg.target_shares else "PARTIAL"
                matched_sugg_id = sugg.id

                lot = (
                    await session.execute(
                        select(TrancheLot)
                        .where(
                            TrancheLot.tranche_set_id == sugg.tranche_set_id,
                            TrancheLot.symbol == sym,
                            TrancheLot.status == "OPEN",
                        )
                        .limit(1)
                    )
                ).scalar_one_or_none()

                if lot is not None:
                    new_total = lot.initial_shares + accepted_qty
                    lot.entry_price = round(
                        (lot.entry_price * lot.initial_shares + price * accepted_qty) / new_total, 6
                    )
                    lot.initial_shares = new_total
                    lot.remaining_shares += accepted_qty
                else:
                    session.add(
                        TrancheLot(
                            tranche_set_id=sugg.tranche_set_id,
                            symbol=sym,
                            initial_shares=accepted_qty,
                            remaining_shares=accepted_qty,
                            entry_price=round(price, 6),
                            entry_date=exec_date,
                            target_sell_date=add_trading_days(exec_date, h_star),
                            status="OPEN",
                        )
                    )

        elif side == "SELL":
            matching_lots = (
                await session.execute(
                    select(TrancheLot)
                    .where(
                        TrancheLot.symbol == sym,
                        TrancheLot.status == "OPEN",
                        TrancheLot.remaining_shares > 0,
                        TrancheLot.target_sell_date <= exec_date,
                    )
                    .order_by(TrancheLot.target_sell_date.asc(), TrancheLot.id.asc())
                )
            ).scalars().all()

            rem_to_sell = qty
            affected_set_ids: set[int] = set()
            for lot in matching_lots:
                if rem_to_sell <= 0:
                    break
                consumed = min(rem_to_sell, lot.remaining_shares)
                lot.remaining_shares -= consumed
                rem_to_sell -= consumed
                if lot.remaining_shares == 0:
                    lot.status = "CLOSED"
                    affected_set_ids.add(lot.tranche_set_id)

                sell_sugg = (
                    await session.execute(
                        select(DailySuggestion)
                        .where(
                            DailySuggestion.lot_id == lot.id,
                            DailySuggestion.side == "SELL",
                            DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
                        )
                        .order_by(DailySuggestion.id.desc())
                        .limit(1)
                    )
                ).scalar_one_or_none()

                if sell_sugg is not None:
                    if matched_sugg_id is None:
                        matched_sugg_id = sell_sugg.id
                    sell_sugg.filled_shares = min(sell_sugg.target_shares, sell_sugg.filled_shares + consumed)
                    sell_sugg.status = "ACCEPTED" if lot.remaining_shares == 0 else "PARTIAL"

            for set_id in affected_set_ids:
                open_rem = (
                    await session.execute(
                        select(func.count(TrancheLot.id)).where(
                            TrancheLot.tranche_set_id == set_id,
                            TrancheLot.status == "OPEN",
                        )
                    )
                ).scalar_one()
                if open_rem == 0:
                    ts = await session.get(TrancheSet, set_id)
                    if ts is not None:
                        ts.status = "CLOSED"

        session.add(
            ProcessedExecution(
                execution_id=ext_id,
                symbol=sym,
                side=side,
                quantity=qty,
                price=price,
                executed_at=executed_at,
                matched_suggestion_id=matched_sugg_id,
            )
        )
        await session.flush()

    return len(parsed)


async def compute_slot_utilization(session: AsyncSession) -> dict:
    """Compute rolling-slot utilization, deployable cash, and next set budget."""
    limits = load_strategy_limits()
    k_tranches = limits["k_tranches"]
    current_trading_date = resolve_valid_trading_date()

    active_sets = int(
        (
            await session.execute(
                select(func.count(TrancheSet.id)).where(TrancheSet.status == "ACTIVE")
            )
        ).scalar_one()
    )
    vacant_slots = max(0, k_tranches - active_sets)

    open_lots_count = int(
        (
            await session.execute(
                select(func.count(TrancheLot.id)).where(TrancheLot.status == "OPEN")
            )
        ).scalar_one()
    )
    matured_sell_count = int(
        (
            await session.execute(
                select(func.count(TrancheLot.id)).where(
                    TrancheLot.status == "OPEN",
                    TrancheLot.remaining_shares > 0,
                    TrancheLot.target_sell_date <= current_trading_date,
                )
            )
        ).scalar_one()
    )

    pending_buys = (
        await session.execute(
            select(DailySuggestion).where(
                DailySuggestion.side == "BUY",
                DailySuggestion.valid_for_date == current_trading_date,
                DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
            )
        )
    ).scalars().all()
    pending_same_day_buy_usd = round(
        sum(max(0, s.target_shares - s.filled_shares) * float(s.ref_price) for s in pending_buys),
        2,
    )

    latest_snap = (
        await session.execute(
            select(CapitalSnapshot).order_by(desc(CapitalSnapshot.recorded_at)).limit(1)
        )
    ).scalar_one_or_none()

    if latest_snap is None:
        deployable_cash_usd = None
        next_set_budget_usd = None
    else:
        deployable_cash_usd = round(
            max(0.0, float(latest_snap.cash_usd) + float(latest_snap.sgov_value_usd) - pending_same_day_buy_usd),
            2,
        )
        next_set_budget_usd = round(deployable_cash_usd / vacant_slots, 2) if vacant_slots > 0 else 0.0

    return {
        "current_trading_date": current_trading_date.isoformat(),
        "active_sets": active_sets,
        "k_tranches": k_tranches,
        "n_max": limits["n_max"],
        "h_star": limits["h_star"],
        "vacant_slots": vacant_slots,
        "pending_same_day_buy_usd": pending_same_day_buy_usd,
        "deployable_cash_usd": deployable_cash_usd,
        "next_set_budget_usd": next_set_budget_usd,
        "open_lots_count": open_lots_count,
        "matured_sell_count": matured_sell_count,
    }


async def sync_account_and_market(source: str = "HOURLY_SYNC") -> dict:
    """Sync Questrade balances, positions, executions, quotes, and append a capital snapshot."""
    now_et = current_et_now()
    current_trading_date = resolve_valid_trading_date(now_et)

    async with async_session_factory() as session:
        account_id = (await get_setting(session, "questrade_account_id") or "").strip()
        refresh_tok = (await get_setting(session, "questrade_refresh_token") or "").strip()
        baseline_raw = await get_setting(session, "launch_baseline_nav_usd")

        if not (account_id and refresh_tok):
            await expire_stale_buy_suggestions(session, current_trading_date)
            await refresh_matured_sell_suggestions(session, current_trading_date)
            msg = "Questrade credentials not configured; skipped live account sync."
            session.add(SyncLog(source=source, status="WARNING", message=msg))
            await set_setting(session, "last_sync_at", utc_now().isoformat())
            await set_setting(session, "last_sync_status", "WARNING")
            await set_setting(session, "last_sync_error", msg)
            await session.commit()
            return {"status": "WARNING", "message": msg}

        try:
            balances_resp = await questrade_client.get_balances(account_id)
            qt_positions = await questrade_client.get_positions(account_id)
            exec_start_date = now_et.date() - timedelta(days=7)
            start_exec = datetime.combine(exec_start_date, time(0, 0), tzinfo=NY_TZ)
            qt_executions = await questrade_client.get_executions(
                account_id, start_time=start_exec, end_time=now_et
            )

            # Parse USD & CAD NAV from Questrade balances
            combined = balances_resp.get("combinedBalances") or balances_resp.get("perCurrencyBalances") or []
            nav_usd = 0.0
            nav_cad = 0.0
            cash_usd = 0.0
            for b in combined:
                ccy = str(b.get("currency", "")).upper()
                if ccy == "USD":
                    nav_usd = float(b.get("totalEquity", 0.0))
                    cash_usd = float(b.get("cash", 0.0))
                elif ccy == "CAD":
                    nav_cad = float(b.get("totalEquity", 0.0))
            if nav_usd <= 0.0 and nav_cad > 0.0:
                nav_usd = round(nav_cad / 1.38, 2)
            if nav_cad <= 0.0 and nav_usd > 0.0:
                nav_cad = round(nav_usd * 1.38, 2)

            # Upsert executions into trades
            trade_ext_ids = {str(ex.get("id") or "") for ex in qt_executions if ex.get("id")}
            existing_trade_ids: set[str] = set()
            if trade_ext_ids:
                existing_trade_ids = set(
                    (
                        await session.execute(
                            select(Trade.external_execution_id).where(
                                Trade.external_execution_id.in_(trade_ext_ids)
                            )
                        )
                    ).scalars().all()
                )
            for ex in qt_executions:
                ext_id = str(ex.get("id") or "")
                if not ext_id or ext_id in existing_trade_ids:
                    continue
                existing_trade_ids.add(ext_id)
                qty = float(ex.get("quantity", 0.0))
                px = float(ex.get("price", 0.0))
                raw_act = str(ex.get("side") or ex.get("action") or "BUY").upper()
                session.add(
                    Trade(
                        external_execution_id=ext_id,
                        questrade_order_id=str(ex.get("orderId") or ""),
                        symbol=str(ex.get("symbol", "")).upper(),
                        action="BUY" if raw_act.startswith("BUY") else "SELL",
                        quantity=qty,
                        price=px,
                        total_usd=round(qty * px, 2),
                        commission=float(ex.get("commission", 0.0)),
                        executed_at=_parse_iso_dt(ex.get("timestamp")),
                        source=source,
                        status="FILLED",
                    )
                )

            # Match fills before expiring stale BUY suggestions
            matched_cnt = await process_questrade_executions(session, qt_executions)
            await expire_stale_buy_suggestions(session, current_trading_date)

            # Resolve live quotes for held positions, open lots, and active suggestions
            held_syms = {
                str(p.get("symbol", "")).upper()
                for p in qt_positions
                if float(p.get("openQuantity", 0.0)) > 0
            }
            open_lots = (
                await session.execute(select(TrancheLot).where(TrancheLot.status == "OPEN"))
            ).scalars().all()
            open_lot_syms = {lot.symbol for lot in open_lots}
            active_sugg_syms = set(
                (
                    await session.execute(
                        select(DailySuggestion.symbol)
                        .where(DailySuggestion.status.in_(["PENDING", "PARTIAL"]))
                        .distinct()
                    )
                ).scalars().all()
            )
            sym_ids = await questrade_client.resolve_symbol_ids(
                session, list(held_syms | open_lot_syms | active_sugg_syms)
            )
            quotes_by_id = await questrade_client.get_quotes(list(sym_ids.values())) if sym_ids else {}
            quote_px = {
                sym: float(quotes_by_id[sid].get("lastTradePrice") or quotes_by_id[sid].get("bidPrice") or 0.0)
                for sym, sid in sym_ids.items()
                if sid in quotes_by_id
            }

            # Open lot shares per symbol for tranche weight calculation
            lot_shares_by_sym: dict[str, int] = {}
            for lot in open_lots:
                lot_shares_by_sym[lot.symbol] = lot_shares_by_sym.get(lot.symbol, 0) + lot.remaining_shares

            # Reconcile OPEN and CLOSED positions
            sector_map = await get_sector_map(session)
            now = utc_now()
            open_db_rows = (
                await session.execute(select(Position).where(Position.status == "OPEN"))
            ).scalars().all()
            open_by_sym = {p.symbol: p for p in open_db_rows}

            seen_open_syms: set[str] = set()
            sgov_value_usd = 0.0
            equity_value_usd = 0.0
            open_equity_count = 0
            price_map = dict(quote_px)

            for qp in qt_positions:
                sym = str(qp.get("symbol", "")).upper()
                qty = float(qp.get("openQuantity", 0.0))
                if not sym or qty <= 0.0:
                    continue
                seen_open_syms.add(sym)
                cur_px = float(quote_px.get(sym) or qp.get("currentPrice") or 0.0)
                if cur_px > 0:
                    price_map[sym] = cur_px
                mkt_val = float(qp.get("currentMarketValue") or (qty * cur_px))
                avg_entry = float(qp.get("averageEntryPrice") or cur_px)
                open_pnl = float(qp.get("openPnl") if qp.get("openPnl") is not None else (cur_px - avg_entry) * qty)
                cost_basis = avg_entry * qty
                pnl_pct = (open_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0

                if sym == CASH_ETF:
                    sgov_value_usd += mkt_val
                else:
                    equity_value_usd += mkt_val
                    open_equity_count += 1

                lot_usd = lot_shares_by_sym.get(sym, 0) * cur_px
                tr_wt = (lot_usd / nav_usd) if nav_usd > 0 else 0.0
                pos = open_by_sym.get(sym)
                if pos is None:
                    pos = Position(
                        symbol=sym,
                        sector="Cash Reserve ETF" if sym == CASH_ETF else sector_map.get(sym, "Unknown"),
                        status="OPEN",
                        buy_in_at=now,
                        avg_entry_price=avg_entry,
                        total_shares_bought=qty,
                    )
                    session.add(pos)

                pos.current_shares = qty
                pos.total_shares_bought = max(pos.total_shares_bought, qty)
                pos.avg_entry_price = avg_entry
                pos.current_price = cur_px
                pos.market_value_usd = round(mkt_val, 2)
                pos.unrealized_pnl_usd = round(open_pnl, 2)
                pos.unrealized_pnl_pct = round(pnl_pct, 2)
                pos.holding_days = _holding_days(now, pos.buy_in_at)
                pos.active_tranche_weight = round(tr_wt, 6)
                pos.updated_at = now

            # Close exited positions
            for sym, pos in open_by_sym.items():
                if sym not in seen_open_syms:
                    exit_px = float(quote_px.get(sym) or pos.current_price or pos.avg_entry_price)
                    cost_basis = pos.avg_entry_price * pos.total_shares_bought
                    realized = (exit_px - pos.avg_entry_price) * pos.total_shares_bought
                    realized_pct = (realized / cost_basis * 100.0) if cost_basis > 0 else 0.0
                    pos.status = "CLOSED"
                    pos.sell_out_at = now
                    pos.exit_price = exit_px
                    pos.realized_pnl_usd = round(realized, 2)
                    pos.realized_pnl_pct = round(realized_pct, 2)
                    pos.current_shares = 0.0
                    pos.market_value_usd = 0.0
                    pos.unrealized_pnl_usd = 0.0
                    pos.unrealized_pnl_pct = 0.0
                    pos.holding_days = _holding_days(now, pos.buy_in_at)
                    pos.active_tranche_weight = 0.0
                    pos.updated_at = now

            await refresh_matured_sell_suggestions(session, current_trading_date, price_map=price_map)

            if not baseline_raw and nav_usd > 0:
                baseline_nav = nav_usd
                await set_setting(session, "launch_baseline_nav_usd", f"{baseline_nav:.4f}")
            else:
                baseline_nav = float(baseline_raw) if baseline_raw else nav_usd

            cum_pnl = round(nav_usd - baseline_nav, 2)
            cum_ret_pct = round((cum_pnl / baseline_nav * 100.0), 4) if baseline_nav > 0 else 0.0

            session.add(
                CapitalSnapshot(
                    source=source,
                    nav_usd=round(nav_usd, 2),
                    nav_cad=round(nav_cad, 2),
                    cash_usd=round(cash_usd, 2),
                    sgov_value_usd=round(sgov_value_usd, 2),
                    equity_value_usd=round(equity_value_usd, 2),
                    cumulative_pnl_usd=cum_pnl,
                    cumulative_return_pct=cum_ret_pct,
                    open_positions_count=open_equity_count,
                )
            )
            msg = f"Synced NAV=${nav_usd:.2f} USD | Open={open_equity_count} | NewFills={matched_cnt}"
            session.add(SyncLog(source=source, status="OK", message=msg))
            await set_setting(session, "last_sync_at", now.isoformat())
            await set_setting(session, "last_sync_status", "OK")
            await set_setting(session, "last_sync_error", "")
            await session.commit()
            return {"status": "OK", "message": msg, "nav_usd": nav_usd}
        except Exception as exc:
            await session.rollback()
            err_msg = f"{type(exc).__name__}: {exc}"
            session.add(SyncLog(source=source, status="ERROR", message=err_msg))
            await set_setting(session, "last_sync_at", utc_now().isoformat())
            await set_setting(session, "last_sync_status", "ERROR")
            await set_setting(session, "last_sync_error", err_msg)
            await session.commit()
            return {"status": "ERROR", "message": err_msg}


async def run_scheduled_strategy() -> None:
    from app.strategy.executor import strategy_executor

    async with async_session_factory() as session:
        try:
            days = await get_setting(session, "schedule_days", "mon,thu") or "mon,thu"
            tz_name = await get_setting(session, "schedule_timezone", "America/New_York") or "America/New_York"
            today = datetime.now(ZoneInfo(tz_name)).date()
            should_run, reason = should_run_strategy_on_date(today, parse_schedule_weekdays(days))
            if not should_run:
                if reason.startswith("NYSE closed"):
                    session.add(
                        SyncLog(
                            source="STRATEGY_SCHEDULE",
                            status="SKIPPED",
                            message=f"Skipped scheduled run: {reason}.",
                        )
                    )
                    await session.commit()
                return
            await strategy_executor.run_strategy(session)
        except Exception as exc:
            await session.rollback()
            session.add(
                SyncLog(
                    source="STRATEGY_SCHEDULE",
                    status="ERROR",
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            await session.commit()


class TradingScheduler:
    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler()
        self._started = False
        self._days = "mon,thu"
        self._time_hhmm = "18:35"
        self._tz = "America/New_York"

    def start(self, days: str = "mon,thu", time_hhmm: str = "18:35", tz: str = "America/New_York") -> None:
        if not self._started:
            self._configure_sync_job(tz)
            self._configure_strategy_job(days, time_hhmm, tz)
            self._scheduler.start()
            self._started = True

    def _configure_sync_job(self, tz: str) -> None:
        trigger = CronTrigger(
            minute=0,
            second=20,
            timezone=ZoneInfo(tz),
            jitter=20,
        )
        self._scheduler.add_job(
            sync_account_and_market,
            trigger=trigger,
            id="hourly_sync",
            replace_existing=True,
            kwargs={"source": "HOURLY_SYNC"},
        )

    def _configure_strategy_job(self, days: str, time_hhmm: str, tz: str) -> None:
        self._days = days
        self._time_hhmm = time_hhmm
        self._tz = tz
        hour_s, min_s = time_hhmm.split(":")
        # Check every weekday so holiday runs roll forward to the next NYSE session.
        trigger = CronTrigger(
            day_of_week="mon-fri",
            hour=int(hour_s),
            minute=int(min_s),
            timezone=ZoneInfo(tz),
        )
        self._scheduler.add_job(
            run_scheduled_strategy,
            trigger=trigger,
            id="strategy_run",
            replace_existing=True,
        )

    def reschedule_strategy(self, days: str, time_hhmm: str, tz: str) -> None:
        if self._started:
            self._configure_sync_job(tz)
            self._configure_strategy_job(days, time_hhmm, tz)

    def stop(self) -> None:
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._started = False

    def get_status(self) -> dict:
        sync_job = self._scheduler.get_job("hourly_sync") if self._started else None
        next_run = None
        if self._started:
            hour_s, min_s = self._time_hhmm.split(":")
            next_dt = next_strategy_run_at(
                datetime.now(timezone.utc),
                parse_schedule_weekdays(self._days),
                int(hour_s),
                int(min_s),
                self._tz,
            )
            next_run = next_dt.isoformat() if next_dt else None
        return {
            "running": self._started,
            "strategy_next_run": next_run,
            "sync_next_run": sync_job.next_run_time.isoformat() if (sync_job and sync_job.next_run_time) else None,
        }


trading_scheduler = TradingScheduler()
