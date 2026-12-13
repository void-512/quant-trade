"""APScheduler jobs for hourly Questrade/market sync and configurable strategy execution."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy import func, select

from app.database import (
    CapitalSnapshot,
    Position,
    SyncLog,
    TargetAllocation,
    Trade,
    Tranche,
    async_session_factory,
    get_setting,
    set_setting,
    utc_now,
)
from app.questrade_client import questrade_client
from app.settings import get_settings
from app.strategy.config import CASH_ETF, UNIVERSE_META_PATH


def _parse_iso_dt(raw: str | None) -> datetime:
    if not raw:
        return utc_now()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return utc_now()


async def sync_account_and_market(source: str = "HOURLY_SYNC") -> dict:
    """Sync Questrade balances, positions, executions, quotes, and append a capital snapshot."""
    settings = get_settings()
    sector_map: dict[str, str] = {}
    if UNIVERSE_META_PATH.exists():
        import pandas as pd

        meta_df = pd.read_parquet(UNIVERSE_META_PATH)[["symbol", "gics_sector"]]
        sector_map = dict(zip(meta_df["symbol"].astype(str), meta_df["gics_sector"].astype(str)))

    async with async_session_factory() as session:
        account_id = (await get_setting(session, "questrade_account_id") or "").strip()
        refresh_tok = (await get_setting(session, "questrade_refresh_token") or "").strip()
        baseline_raw = await get_setting(session, "launch_baseline_nav_usd")

        if not (account_id and refresh_tok):
            msg = "Questrade credentials not configured; skipped live account sync."
            session.add(SyncLog(source=source, status="WARNING", message=msg))
            await set_setting(session, "last_sync_at", utc_now().isoformat())
            await set_setting(session, "last_sync_status", "WARNING")
            await set_setting(session, "last_sync_error", msg)

            has_snap = (await session.execute(select(CapitalSnapshot.id).limit(1))).first()
            if has_snap is None:
                nav_usd = float(settings.default_nav_usd)
                baseline = float(baseline_raw) if baseline_raw else nav_usd
                if not baseline_raw:
                    await set_setting(session, "launch_baseline_nav_usd", f"{baseline:.4f}")
                session.add(
                    CapitalSnapshot(
                        source=source,
                        nav_usd=nav_usd,
                        nav_cad=round(nav_usd * 1.38, 2),
                        cash_usd=nav_usd,
                        sgov_value_usd=0.0,
                        equity_value_usd=0.0,
                        cumulative_pnl_usd=0.0,
                        cumulative_return_pct=0.0,
                        open_positions_count=0,
                    )
                )
            await session.commit()
            return {"status": "WARNING", "message": msg}

        try:
            balances_resp = await questrade_client.get_balances(account_id)
            qt_positions = await questrade_client.get_positions(account_id)
            start_exec = utc_now() - timedelta(days=30)
            qt_executions = await questrade_client.get_executions(account_id, start_time=start_exec)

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
            for ex in qt_executions:
                ext_id = str(ex.get("id") or "")
                if not ext_id:
                    continue
                exists = (
                    await session.execute(select(Trade.id).where(Trade.external_execution_id == ext_id))
                ).first()
                if exists is None:
                    qty = float(ex.get("quantity", 0.0))
                    px = float(ex.get("price", 0.0))
                    session.add(
                        Trade(
                            external_execution_id=ext_id,
                            questrade_order_id=str(ex.get("orderId") or ""),
                            symbol=str(ex.get("symbol", "")).upper(),
                            action=str(ex.get("action", "BUY")).upper(),
                            quantity=qty,
                            price=px,
                            total_usd=round(qty * px, 2),
                            commission=float(ex.get("commission", 0.0)),
                            executed_at=_parse_iso_dt(ex.get("timestamp")),
                            source=source,
                            status="FILLED",
                        )
                    )

            # Resolve live quotes for held + suggested symbols
            held_syms = [str(p.get("symbol", "")).upper() for p in qt_positions if float(p.get("openQuantity", 0.0)) > 0]
            latest_sugg_syms = (
                await session.execute(select(TargetAllocation.symbol).distinct().limit(30))
            ).scalars().all()
            sym_ids = await questrade_client.resolve_symbol_ids(session, list(set(held_syms) | set(latest_sugg_syms)))
            quotes_by_id = await questrade_client.get_quotes(list(sym_ids.values())) if sym_ids else {}
            quote_px = {
                sym: float(quotes_by_id[sid].get("lastTradePrice") or quotes_by_id[sid].get("bidPrice") or 0.0)
                for sym, sid in sym_ids.items()
                if sid in quotes_by_id
            }

            # Active tranche weights per symbol
            tranche_rows = (await session.execute(select(Tranche))).scalars().all()
            tranche_usd_map: dict[str, float] = {}
            for tr in tranche_rows:
                for p in json.loads(tr.positions_json or "[]"):
                    s = str(p["symbol"]).upper()
                    tranche_usd_map[s] = tranche_usd_map.get(s, 0.0) + float(p.get("usd", 0.0))

            # Reconcile OPEN and CLOSED positions
            now = utc_now()
            open_db_rows = (
                await session.execute(select(Position).where(Position.status == "OPEN"))
            ).scalars().all()
            open_by_sym = {p.symbol: p for p in open_db_rows}

            seen_open_syms: set[str] = set()
            sgov_value_usd = 0.0
            equity_value_usd = 0.0
            open_equity_count = 0

            for qp in qt_positions:
                sym = str(qp.get("symbol", "")).upper()
                qty = float(qp.get("openQuantity", 0.0))
                if not sym or qty <= 0.0:
                    continue
                seen_open_syms.add(sym)
                cur_px = float(quote_px.get(sym) or qp.get("currentPrice") or 0.0)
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

                tr_wt = (tranche_usd_map.get(sym, 0.0) / nav_usd) if nav_usd > 0 else 0.0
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
                pos.holding_days = max(0, (now - pos.buy_in_at).days)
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
                    pos.holding_days = max(0, (now - pos.buy_in_at).days)
                    pos.active_tranche_weight = 0.0
                    pos.updated_at = now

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
            msg = f"Synced NAV=${nav_usd:.2f} USD | Open={open_equity_count} | Executions={len(qt_executions)}"
            session.add(SyncLog(source=source, status="OK", message=msg))
            await set_setting(session, "last_sync_at", now.isoformat())
            await set_setting(session, "last_sync_status", "OK")
            await set_setting(session, "last_sync_error", "")
            await session.commit()
            return {"status": "OK", "message": msg, "nav_usd": nav_usd}
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            session.add(SyncLog(source=source, status="ERROR", message=err_msg))
            await set_setting(session, "last_sync_at", utc_now().isoformat())
            await set_setting(session, "last_sync_status", "ERROR")
            await set_setting(session, "last_sync_error", err_msg)

            has_snap = (await session.execute(select(func.count(CapitalSnapshot.id)))).scalar_one()
            if has_snap == 0:
                nav_usd = float(settings.default_nav_usd)
                baseline = float(baseline_raw) if baseline_raw else nav_usd
                if not baseline_raw:
                    await set_setting(session, "launch_baseline_nav_usd", f"{baseline:.4f}")
                session.add(
                    CapitalSnapshot(
                        source=source,
                        nav_usd=nav_usd,
                        nav_cad=round(nav_usd * 1.38, 2),
                        cash_usd=nav_usd,
                        sgov_value_usd=0.0,
                        equity_value_usd=0.0,
                        cumulative_pnl_usd=0.0,
                        cumulative_return_pct=0.0,
                        open_positions_count=0,
                    )
                )
            await session.commit()
            return {"status": "ERROR", "message": err_msg}


async def run_scheduled_strategy() -> None:
    from app.strategy.executor import strategy_executor

    async with async_session_factory() as session:
        auto_exec = (await get_setting(session, "auto_execute", "false") or "false").lower() == "true"
        if not auto_exec:
            session.add(
                SyncLog(
                    source="STRATEGY_SCHEDULE",
                    status="SKIPPED",
                    message="Scheduled strategy execution skipped because auto-execute is disabled.",
                )
            )
            await session.commit()
            return
        await strategy_executor.run_strategy(session)


class TradingScheduler:
    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler()
        self._started = False

    def start(self, days: str = "mon,thu", time_hhmm: str = "18:35", tz: str = "America/New_York") -> None:
        if not self._started:
            self._scheduler.add_job(
                sync_account_and_market,
                trigger=IntervalTrigger(hours=1),
                id="hourly_sync",
                replace_existing=True,
                kwargs={"source": "HOURLY_SYNC"},
            )
            self._configure_strategy_job(days, time_hhmm, tz)
            self._scheduler.start()
            self._started = True

    def _configure_strategy_job(self, days: str, time_hhmm: str, tz: str) -> None:
        hour_s, min_s = time_hhmm.split(":")
        trigger = CronTrigger(
            day_of_week=days,
            hour=int(hour_s),
            minute=int(min_s),
            timezone=ZoneInfo(tz),
        )
        self._scheduler.add_job(
            run_scheduled_strategy,
            trigger=trigger,
            id="strategy_execution",
            replace_existing=True,
        )

    def reschedule_strategy(self, days: str, time_hhmm: str, tz: str) -> None:
        if self._started:
            self._configure_strategy_job(days, time_hhmm, tz)

    def stop(self) -> None:
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._started = False

    def get_status(self) -> dict:
        strat_job = self._scheduler.get_job("strategy_execution") if self._started else None
        sync_job = self._scheduler.get_job("hourly_sync") if self._started else None
        return {
            "running": self._started,
            "strategy_next_run": strat_job.next_run_time.isoformat() if (strat_job and strat_job.next_run_time) else None,
            "sync_next_run": sync_job.next_run_time.isoformat() if (sync_job and sync_job.next_run_time) else None,
        }


trading_scheduler = TradingScheduler()
