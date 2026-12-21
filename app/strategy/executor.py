"""Strategy runner wiring rollover, 16-slot sizing, ML inference, and SQLite persistence."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import (
    CapitalSnapshot,
    DailySuggestion,
    Position,
    StrategyRun,
    SyncLog,
    TrancheLot,
    TrancheSet,
    get_setting,
    utc_now,
)
from app.notifier import send_strategy_notification
from app.scheduler import (
    expire_stale_buy_suggestions,
    refresh_matured_sell_suggestions,
    sync_account_and_market,
)
from app.settings import get_settings
from app.strategy.config import load_strategy_config
from app.trading_calendar import add_trading_days, current_et_now, resolve_valid_trading_date


class StrategyExecutor:
    def __init__(self) -> None:
        self._run_lock = asyncio.Lock()

    async def _compute_plan_in_subprocess(self, payload: dict) -> dict:
        settings = get_settings()
        with tempfile.TemporaryDirectory(prefix="qt-strategy-") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            in_path = tmp_dir / "input.json"
            out_path = tmp_dir / "output.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")

            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "app.strategy.worker",
                "run-inference",
                "--input",
                str(in_path),
                "--output",
                str(out_path),
                cwd=str(settings.project_root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _stdout, stderr = await proc.communicate()
            except BaseException:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                raise

            result: dict | None = None
            if out_path.exists():
                try:
                    raw = out_path.read_text(encoding="utf-8").strip()
                    if raw:
                        result = json.loads(raw)
                except json.JSONDecodeError:
                    result = None

            if proc.returncode != 0 or not result or not result.get("ok"):
                err_type = (result or {}).get("error_type", "RuntimeError")
                err_msg = (result or {}).get("error")
                if not err_msg:
                    stderr_tail = stderr.decode("utf-8", errors="replace").strip()[-1000:]
                    err_msg = f"Strategy worker failed (exit {proc.returncode}): {stderr_tail}"
                if err_type == "ValueError":
                    raise ValueError(err_msg)
                raise RuntimeError(err_msg)

            return result["plan"]

    async def run_strategy(self, session: AsyncSession) -> StrategyRun:
        if self._run_lock.locked():
            raise RuntimeError("A strategy run is already in progress.")

        async with self._run_lock:
            sync_result = await sync_account_and_market(source="STRATEGY_SYNC")
            if sync_result.get("status") == "ERROR":
                raise RuntimeError(
                    "Pre-strategy Questrade sync failed; aborting strategy run to avoid stale data: "
                    f"{sync_result.get('message', 'unknown error')}"
                )
            session.expire_all()

            now_et = current_et_now()
            valid_for_date = resolve_valid_trading_date(now_et)
            cfg = load_strategy_config()
            k_tranches = int(cfg.get("k_tranches", 16))
            h_star = int(cfg.get("h_star", 40))
            min_adj = float(await get_setting(session, "min_adj_usd", str(cfg.get("min_adj_usd", 2.50))) or 2.50)

            await expire_stale_buy_suggestions(session, valid_for_date)

            pos_rows = (
                await session.execute(select(Position).where(Position.status == "OPEN"))
            ).scalars().all()
            live_prices = {
                p.symbol: float(p.current_price)
                for p in pos_rows
                if p.current_price and p.current_price > 0
            }
            matured_sell_count = await refresh_matured_sell_suggestions(
                session, valid_for_date, price_map=live_prices
            )

            latest_snap = (
                await session.execute(
                    select(CapitalSnapshot).order_by(desc(CapitalSnapshot.recorded_at)).limit(1)
                )
            ).scalar_one_or_none()
            nav_usd = float(latest_snap.nav_usd) if latest_snap else 0.0
            if nav_usd <= 0.0:
                raise RuntimeError(
                    "No portfolio NAV data available yet. Configure Questrade credentials and sync account data first."
                )

            cash_usd = float(latest_snap.cash_usd)
            sgov_value_usd = float(latest_snap.sgov_value_usd)

            active_sets = int(
                (
                    await session.execute(
                        select(func.count(TrancheSet.id)).where(TrancheSet.status == "ACTIVE")
                    )
                ).scalar_one()
            )
            existing_set = (
                await session.execute(
                    select(TrancheSet).where(TrancheSet.valid_for_date == valid_for_date).limit(1)
                )
            ).scalar_one_or_none()

            open_lots = (
                await session.execute(select(TrancheLot).where(TrancheLot.status == "OPEN"))
            ).scalars().all()
            open_lot_shares: dict[str, int] = {}
            for lot in open_lots:
                open_lot_shares[lot.symbol] = open_lot_shares.get(lot.symbol, 0) + lot.remaining_shares

            if active_sets >= k_tranches or existing_set is not None:
                if active_sets >= k_tranches:
                    notes = f"All {k_tranches} slots active; refreshed {matured_sell_count} matured SELL suggestion(s)."
                else:
                    notes = (
                        f"TrancheSet #{existing_set.id} already exists for {valid_for_date.isoformat()}; "
                        f"refreshed {matured_sell_count} matured SELL suggestion(s)."
                    )
                run = StrategyRun(
                    signal_date=valid_for_date.isoformat(),
                    status="COMPLETED",
                    nav_usd=round(nav_usd, 2),
                    conviction_equity_ratio=round(float(latest_snap.equity_value_usd) / nav_usd, 6),
                    sgov_allocation_usd=round(sgov_value_usd, 2),
                    sgov_weight=round(sgov_value_usd / nav_usd, 6),
                    active_equity_count=len(open_lot_shares),
                    orders_count=matured_sell_count,
                    notes=notes,
                )
                session.add(run)
                await session.flush()
                session.add(SyncLog(source="STRATEGY_RUN", status="OK", message=f"Run #{run.id} | {notes}"))
                await session.commit()
                await session.refresh(run)
                await send_strategy_notification(session, run, valid_for_date)
                return run

            vacant_slots = k_tranches - active_sets
            pending_buys = (
                await session.execute(
                    select(DailySuggestion).where(
                        DailySuggestion.side == "BUY",
                        DailySuggestion.valid_for_date == valid_for_date,
                        DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
                    )
                )
            ).scalars().all()
            pending_same_day_buy_usd = sum(
                max(0, s.target_shares - s.filled_shares) * float(s.ref_price) for s in pending_buys
            )
            deployable_cash_usd = max(0.0, cash_usd + sgov_value_usd - pending_same_day_buy_usd)
            set_budget_usd = deployable_cash_usd / vacant_slots

            plan = await self._compute_plan_in_subprocess(
                {
                    "cfg": cfg,
                    "nav_usd": nav_usd,
                    "set_budget_usd": set_budget_usd,
                    "open_lot_shares": open_lot_shares,
                    "live_prices": live_prices,
                    "min_order_usd": min_adj,
                    "exec_date": valid_for_date.isoformat(),
                }
            )

            buy_suggestions = plan["buy_suggestions"]
            if buy_suggestions:
                ts = TrancheSet(
                    run_at=utc_now(),
                    valid_for_date=valid_for_date,
                    target_sell_date=add_trading_days(valid_for_date, h_star),
                    allocated_usd=plan["allocated_usd"],
                    status="ACTIVE",
                )
                session.add(ts)
                await session.flush()

                for item in buy_suggestions:
                    session.add(
                        DailySuggestion(
                            tranche_set_id=ts.id,
                            lot_id=None,
                            valid_for_date=valid_for_date,
                            side="BUY",
                            symbol=item["symbol"],
                            target_shares=item["target_shares"],
                            filled_shares=0,
                            ref_price=item["ref_price"],
                            target_usd=item["target_usd"],
                            status="PENDING",
                        )
                    )
                notes = (
                    f"Created Set #{ts.id} for {valid_for_date.isoformat()} "
                    f"({len(buy_suggestions)} BUY, {matured_sell_count} SELL; budget ${set_budget_usd:.2f})."
                )
            else:
                notes = (
                    f"No BUY suggestions above threshold for {valid_for_date.isoformat()} "
                    f"({matured_sell_count} SELL; budget ${set_budget_usd:.2f})."
                )

            active_syms = set(open_lot_shares) | {item["symbol"] for item in buy_suggestions}
            run = StrategyRun(
                signal_date=plan["signal_date"],
                status="COMPLETED",
                nav_usd=round(nav_usd, 2),
                conviction_equity_ratio=plan["conviction_equity_ratio"],
                sgov_allocation_usd=round(sgov_value_usd, 2),
                sgov_weight=round(sgov_value_usd / nav_usd, 6),
                active_equity_count=len(active_syms),
                orders_count=len(buy_suggestions) + matured_sell_count,
                notes=notes,
            )
            session.add(run)
            await session.flush()
            session.add(
                SyncLog(
                    source="STRATEGY_RUN",
                    status="OK",
                    message=f"Run #{run.id} | ValidFor={valid_for_date.isoformat()} | {notes}",
                )
            )
            await session.commit()
            await session.refresh(run)
            await send_strategy_notification(session, run, valid_for_date)
            return run


strategy_executor = StrategyExecutor()
