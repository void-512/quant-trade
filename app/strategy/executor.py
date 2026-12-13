"""Live strategy executor wiring inference, portfolio consolidation, Questrade orders, and SQLite."""
from __future__ import annotations

import asyncio
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

from sqlalchemy import delete, desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import (
    CapitalSnapshot,
    Position,
    StrategyRun,
    SyncLog,
    TargetAllocation,
    Trade,
    Tranche,
    get_setting,
    set_setting,
    utc_now,
)
from app.questrade_client import questrade_client
from app.settings import get_settings
from app.strategy.config import load_strategy_config


class StrategyExecutor:
    def __init__(self) -> None:
        self._run_lock = asyncio.Lock()

    async def _load_tranches_and_count(self, session: AsyncSession) -> tuple[list[dict], int]:
        rows = (await session.execute(select(Tranche).order_by(Tranche.rebalance_idx.asc()))).scalars().all()
        tranches = [
            {
                "rebalance_idx": r.rebalance_idx,
                "signal_date": r.signal_date,
                "positions": json.loads(r.positions_json or "[]"),
                "sgov_usd": float(r.sgov_usd),
            }
            for r in rows
        ]
        reb_cnt_raw = await get_setting(session, "rebalance_count", str(len(tranches)))
        return tranches, int(reb_cnt_raw or len(tranches))

    async def _persist_tranches(self, session: AsyncSession, tranches: list[dict], next_reb_count: int) -> None:
        await session.execute(delete(Tranche))
        for tr in tranches:
            session.add(
                Tranche(
                    rebalance_idx=int(tr["rebalance_idx"]),
                    signal_date=str(tr.get("signal_date", "")),
                    positions_json=json.dumps(tr.get("positions", [])),
                    sgov_usd=float(tr.get("sgov_usd", 0.0)),
                )
            )
        await set_setting(session, "rebalance_count", str(next_reb_count))

    async def _get_portfolio_state(self, session: AsyncSession) -> tuple[float, dict[str, float], dict[str, float], dict[str, float]]:
        settings = get_settings()
        account_id = (await get_setting(session, "questrade_account_id") or "").strip()
        refresh_tok = (await get_setting(session, "questrade_refresh_token") or "").strip()

        nav_usd = 0.0
        cur_pos_usd: dict[str, float] = {}
        cur_shares: dict[str, float] = {}
        live_prices: dict[str, float] = {}

        if account_id and refresh_tok:
            try:
                bal = await questrade_client.get_balances(account_id)
                for b in bal.get("combinedBalances") or bal.get("perCurrencyBalances") or []:
                    if str(b.get("currency", "")).upper() == "USD":
                        nav_usd = float(b.get("totalEquity", 0.0))
                        break
                qt_pos = await questrade_client.get_positions(account_id)
                for qp in qt_pos:
                    sym = str(qp.get("symbol", "")).upper()
                    qty = float(qp.get("openQuantity", 0.0))
                    if sym and qty > 0:
                        px = float(qp.get("currentPrice") or 0.0)
                        val = float(qp.get("currentMarketValue") or (qty * px))
                        cur_pos_usd[sym] = val
                        cur_shares[sym] = qty
                        if px > 0:
                            live_prices[sym] = px
            except Exception:
                pass

        if nav_usd <= 0.0:
            latest_snap = (
                await session.execute(select(CapitalSnapshot).order_by(desc(CapitalSnapshot.recorded_at)).limit(1))
            ).scalar_one_or_none()
            nav_usd = float(latest_snap.nav_usd) if latest_snap and latest_snap.nav_usd > 0 else float(settings.default_nav_usd)

        if not cur_pos_usd:
            open_rows = (await session.execute(select(Position).where(Position.status == "OPEN"))).scalars().all()
            for p in open_rows:
                cur_pos_usd[p.symbol] = float(p.market_value_usd)
                cur_shares[p.symbol] = float(p.current_shares)
                if p.current_price > 0:
                    live_prices[p.symbol] = float(p.current_price)

        return nav_usd, cur_pos_usd, cur_shares, live_prices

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
            cfg = load_strategy_config()
            min_adj = float(await get_setting(session, "min_adj_usd", str(cfg.get("min_adj_usd", 2.50))) or 2.50)

            active_tranches, reb_count = await self._load_tranches_and_count(session)
            nav_usd, cur_pos_usd, cur_shares, live_prices = await self._get_portfolio_state(session)

            tz_name = await get_setting(session, "schedule_timezone", "America/New_York") or "America/New_York"
            exec_date = datetime.now(ZoneInfo(tz_name)).date()

            plan = await self._compute_plan_in_subprocess(
                {
                    "cfg": cfg,
                    "active_tranches": active_tranches,
                    "rebalance_count": reb_count,
                    "nav_usd": nav_usd,
                    "current_positions_usd": cur_pos_usd if cur_pos_usd else None,
                    "current_shares": cur_shares,
                    "live_prices": live_prices,
                    "min_order_usd": min_adj,
                    "exec_date": exec_date.isoformat(),
                }
            )

            run = StrategyRun(
                signal_date=plan["signal_date"],
                status="EXECUTING",
                nav_usd=plan["nav_usd"],
                conviction_equity_ratio=plan["conviction_equity_ratio"],
                sgov_allocation_usd=plan["sgov_allocation_usd"],
                sgov_weight=plan["sgov_weight"],
                active_equity_count=plan["active_equity_count"],
                orders_count=len(plan["orders"]),
            )
            session.add(run)
            await session.flush()

            for alloc in plan["target_allocations"]:
                session.add(TargetAllocation(run_id=run.id, **alloc))

            exec_notes = await self._submit_orders(session, plan["orders"], source="STRATEGY_LIVE")
            await self._persist_tranches(session, plan["updated_tranches"], plan["next_rebalance_count"])
            run.status = "EXECUTED"
            run.notes = exec_notes
            await self._record_live_snapshot(session, nav_usd, plan, source="STRATEGY_LIVE")

            session.add(
                SyncLog(
                    source="STRATEGY_LIVE",
                    status="OK",
                    message=f"Run #{run.id} | Signal={run.signal_date} | Equities={run.active_equity_count}/20 | Orders={run.orders_count}",
                )
            )
            await session.commit()
            await session.refresh(run)
            return run

    async def _submit_orders(self, session: AsyncSession, orders: list[dict], source: str) -> str:
        account_id = (await get_setting(session, "questrade_account_id") or "").strip()
        refresh_tok = (await get_setting(session, "questrade_refresh_token") or "").strip()
        if not (account_id and refresh_tok):
            raise RuntimeError("Questrade credentials are not configured for live order submission.")

        if not orders:
            return "No orders above minimum threshold."

        syms = [o["symbol"] for o in orders]
        sym_ids = await questrade_client.resolve_symbol_ids(session, syms)
        submitted = 0
        failed = 0
        now = utc_now()

        for od in orders:
            sym = od["symbol"]
            sid = sym_ids.get(sym)
            qty = float(od.get("est_shares", 0.0))
            if not sid or qty <= 0:
                failed += 1
                continue
            try:
                resp = await questrade_client.place_order(
                    account_id=account_id,
                    symbol_id=sid,
                    quantity=qty,
                    action=od["action"],
                    order_type="Market",
                    time_in_force="Day",
                )
                order_id = str(resp.get("orderId") or (resp.get("orders") or [{}])[0].get("id") or "")
                session.add(
                    Trade(
                        questrade_order_id=order_id or None,
                        symbol=sym,
                        action=od["action"],
                        quantity=qty,
                        price=float(od.get("ref_close", 0.0)),
                        total_usd=float(od.get("usd_amount", 0.0)),
                        commission=0.0,
                        executed_at=now,
                        source=source,
                        status="SUBMITTED",
                    )
                )
                submitted += 1
            except Exception:
                failed += 1

        return f"Submitted {submitted} orders to Questrade ({failed} failed)."

    async def _record_live_snapshot(self, session: AsyncSession, nav_usd: float, plan: dict, source: str) -> None:
        baseline_raw = await get_setting(session, "launch_baseline_nav_usd")
        baseline = float(baseline_raw) if baseline_raw else nav_usd
        cum_pnl = round(nav_usd - baseline, 2)
        cum_ret = round((cum_pnl / baseline * 100.0), 4) if baseline > 0 else 0.0
        sgov_u = float(plan["sgov_allocation_usd"])
        eq_u = max(0.0, round(nav_usd - sgov_u, 2))
        session.add(
            CapitalSnapshot(
                source=source,
                nav_usd=round(nav_usd, 2),
                nav_cad=round(nav_usd * 1.38, 2),
                cash_usd=0.0,
                sgov_value_usd=round(sgov_u, 2),
                equity_value_usd=eq_u,
                cumulative_pnl_usd=cum_pnl,
                cumulative_return_pct=cum_ret,
                open_positions_count=int(plan["active_equity_count"]),
            )
        )


strategy_executor = StrategyExecutor()
