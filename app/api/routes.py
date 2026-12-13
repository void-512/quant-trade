"""FastAPI REST endpoints for the quantitative trading dashboard."""
from __future__ import annotations

from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    is_secure_request,
    require_auth,
    verify_password,
    verify_session_token,
)
from app.database import (
    CapitalSnapshot,
    Position,
    StrategyRun,
    SyncLog,
    TargetAllocation,
    Trade,
    Tranche,
    get_all_settings,
    get_db,
    get_setting,
    set_setting,
)
from app.questrade_client import QuestradeAuthError, questrade_client
from app.scheduler import sync_account_and_market, trading_scheduler
from app.settings import get_settings
from app.strategy.config import load_strategy_config

auth_router = APIRouter(prefix="/api/auth", tags=["auth"])
router = APIRouter(prefix="/api", tags=["trading"], dependencies=[Depends(require_auth)])

VALID_DAYS = {"mon", "tue", "wed", "thu", "fri", "sat", "sun"}


class LoginRequest(BaseModel):
    password: str


@auth_router.get("/status")
async def auth_status(request: Request, session: AsyncSession = Depends(get_db)) -> dict:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    authenticated = await verify_session_token(session, token)
    return {"authenticated": authenticated}


@auth_router.post("/login")
async def auth_login(
    req: LoginRequest,
    request: Request,
    response: Response,
    session: AsyncSession = Depends(get_db),
) -> dict:
    if not get_settings().effective_login_pwd:
        raise HTTPException(status_code=503, detail="Dashboard password is not configured in .env")
    if not verify_password(req.password):
        raise HTTPException(status_code=401, detail="Invalid password")
    token = await create_session_token(session)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_secure_request(request),
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )
    return {"authenticated": True}


@auth_router.post("/logout")
async def auth_logout(response: Response) -> dict:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"authenticated": False}


class SettingsUpdateRequest(BaseModel):
    schedule_days: list[str] | None = None
    schedule_time: str | None = None
    schedule_timezone: str | None = None
    auto_execute: bool | None = None
    min_adj_usd: float | None = Field(default=None, ge=0.0)
    questrade_account_id: str | None = None
    questrade_refresh_token: str | None = None


def _serialize_run(run: StrategyRun, include_allocations: bool = False) -> dict:
    out = {
        "id": run.id,
        "run_at": run.run_at.isoformat() if run.run_at else None,
        "signal_date": run.signal_date,
        "status": run.status,
        "nav_usd": run.nav_usd,
        "conviction_equity_ratio": run.conviction_equity_ratio,
        "sgov_allocation_usd": run.sgov_allocation_usd,
        "sgov_weight": run.sgov_weight,
        "active_equity_count": run.active_equity_count,
        "orders_count": run.orders_count,
        "notes": run.notes,
    }
    if include_allocations:
        allocs = sorted(
            run.allocations,
            key=lambda a: (1 if a.is_cash_etf else (2 if a.rank == 0 else 0), a.rank),
        )
        out["allocations"] = [
            {
                "id": a.id,
                "rank": a.rank,
                "symbol": a.symbol,
                "sector": a.sector,
                "is_cash_etf": a.is_cash_etf,
                "ensemble_score": a.ensemble_score,
                "z_score": a.z_score,
                "target_weight": a.target_weight,
                "target_usd": a.target_usd,
                "target_shares": a.target_shares,
                "current_usd": a.current_usd,
                "current_shares": a.current_shares,
                "ref_price": a.ref_price,
                "delta_usd": a.delta_usd,
                "delta_shares": a.delta_shares,
                "action": a.action,
                "reason": a.reason,
            }
            for a in allocs
        ]
    return out


@router.get("/dashboard")
async def get_dashboard(session: AsyncSession = Depends(get_db)) -> dict:
    snaps = (
        await session.execute(select(CapitalSnapshot).order_by(CapitalSnapshot.recorded_at.asc()))
    ).scalars().all()
    latest_snap = snaps[-1] if snaps else None

    baseline_raw = await get_setting(session, "launch_baseline_nav_usd")
    baseline_nav = float(baseline_raw) if baseline_raw else (latest_snap.nav_usd if latest_snap else 0.0)

    tranche_cnt = (await session.execute(select(func.count(Tranche.id)))).scalar_one()
    cfg = load_strategy_config()

    latest_run = (
        await session.execute(select(StrategyRun).order_by(desc(StrategyRun.run_at)).limit(1))
    ).scalar_one_or_none()

    qt_status = await questrade_client.get_status(session)
    sched_status = trading_scheduler.get_status()

    return {
        "latest_snapshot": {
            "recorded_at": latest_snap.recorded_at.isoformat() if latest_snap else None,
            "nav_usd": latest_snap.nav_usd if latest_snap else 0.0,
            "nav_cad": latest_snap.nav_cad if latest_snap else 0.0,
            "cash_usd": latest_snap.cash_usd if latest_snap else 0.0,
            "sgov_value_usd": latest_snap.sgov_value_usd if latest_snap else 0.0,
            "equity_value_usd": latest_snap.equity_value_usd if latest_snap else 0.0,
            "cumulative_pnl_usd": latest_snap.cumulative_pnl_usd if latest_snap else 0.0,
            "cumulative_return_pct": latest_snap.cumulative_return_pct if latest_snap else 0.0,
            "open_positions_count": latest_snap.open_positions_count if latest_snap else 0,
        },
        "baseline_nav_usd": baseline_nav,
        "tranches": {
            "active_count": tranche_cnt,
            "k_tranches": int(cfg.get("k_tranches", 16)),
        },
        "capital_history": [
            {
                "recorded_at": s.recorded_at.isoformat(),
                "nav_usd": s.nav_usd,
                "nav_cad": s.nav_cad,
                "equity_value_usd": s.equity_value_usd,
                "sgov_value_usd": s.sgov_value_usd,
                "cash_usd": s.cash_usd,
                "cumulative_return_pct": s.cumulative_return_pct,
                "source": s.source,
            }
            for s in snaps[-500:]
        ],
        "latest_run": _serialize_run(latest_run, include_allocations=False) if latest_run else None,
        "questrade": qt_status,
        "scheduler": sched_status,
    }


@router.get("/capital-history")
async def get_capital_history(
    limit: int = Query(default=500, ge=1, le=5000),
    session: AsyncSession = Depends(get_db),
) -> list[dict]:
    snaps = (
        await session.execute(select(CapitalSnapshot).order_by(desc(CapitalSnapshot.recorded_at)).limit(limit))
    ).scalars().all()
    return [
        {
            "id": s.id,
            "recorded_at": s.recorded_at.isoformat(),
            "source": s.source,
            "nav_usd": s.nav_usd,
            "nav_cad": s.nav_cad,
            "cash_usd": s.cash_usd,
            "sgov_value_usd": s.sgov_value_usd,
            "equity_value_usd": s.equity_value_usd,
            "cumulative_pnl_usd": s.cumulative_pnl_usd,
            "cumulative_return_pct": s.cumulative_return_pct,
            "open_positions_count": s.open_positions_count,
        }
        for s in reversed(snaps)
    ]


@router.get("/positions")
async def get_positions(
    status: str = Query(default="all", pattern="^(all|open|closed)$"),
    session: AsyncSession = Depends(get_db),
) -> dict:
    stmt = select(Position).order_by(Position.status.asc(), desc(Position.market_value_usd), Position.symbol.asc())
    if status == "open":
        stmt = stmt.where(Position.status == "OPEN")
    elif status == "closed":
        stmt = stmt.where(Position.status == "CLOSED")

    rows = (await session.execute(stmt)).scalars().all()
    total_unrealized = round(sum(r.unrealized_pnl_usd for r in rows if r.status == "OPEN"), 2)
    total_realized = round(sum(r.realized_pnl_usd for r in rows if r.status == "CLOSED"), 2)

    return {
        "summary": {
            "total_count": len(rows),
            "open_count": sum(1 for r in rows if r.status == "OPEN"),
            "closed_count": sum(1 for r in rows if r.status == "CLOSED"),
            "total_unrealized_pnl_usd": total_unrealized,
            "total_realized_pnl_usd": total_realized,
        },
        "positions": [
            {
                "id": r.id,
                "symbol": r.symbol,
                "sector": r.sector,
                "status": r.status,
                "buy_in_at": r.buy_in_at.isoformat() if r.buy_in_at else None,
                "avg_entry_price": r.avg_entry_price,
                "total_shares_bought": r.total_shares_bought,
                "current_shares": r.current_shares,
                "current_price": r.current_price,
                "market_value_usd": r.market_value_usd,
                "unrealized_pnl_usd": r.unrealized_pnl_usd,
                "unrealized_pnl_pct": r.unrealized_pnl_pct,
                "sell_out_at": r.sell_out_at.isoformat() if r.sell_out_at else None,
                "exit_price": r.exit_price,
                "realized_pnl_usd": r.realized_pnl_usd,
                "realized_pnl_pct": r.realized_pnl_pct,
                "holding_days": r.holding_days,
                "active_tranche_weight": r.active_tranche_weight,
            }
            for r in rows
        ],
    }


@router.get("/trades")
async def get_trades(
    limit: int = Query(default=100, ge=1, le=1000),
    session: AsyncSession = Depends(get_db),
) -> list[dict]:
    rows = (await session.execute(select(Trade).order_by(desc(Trade.executed_at)).limit(limit))).scalars().all()
    return [
        {
            "id": r.id,
            "questrade_order_id": r.questrade_order_id,
            "symbol": r.symbol,
            "action": r.action,
            "quantity": r.quantity,
            "price": r.price,
            "total_usd": r.total_usd,
            "commission": r.commission,
            "executed_at": r.executed_at.isoformat(),
            "source": r.source,
            "status": r.status,
        }
        for r in rows
    ]


@router.get("/suggestions")
async def get_suggestions(
    run_id: int | None = Query(default=None),
    session: AsyncSession = Depends(get_db),
) -> dict:
    if run_id is not None:
        run = await session.get(StrategyRun, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Strategy run not found")
    else:
        run = (
            await session.execute(select(StrategyRun).order_by(desc(StrategyRun.run_at)).limit(1))
        ).scalar_one_or_none()

    if run is None:
        return {"run": None, "allocations": []}

    data = _serialize_run(run, include_allocations=True)
    return {"run": {k: v for k, v in data.items() if k != "allocations"}, "allocations": data["allocations"]}


@router.get("/runs")
async def get_runs(
    limit: int = Query(default=30, ge=1, le=200),
    session: AsyncSession = Depends(get_db),
) -> dict:
    runs = (await session.execute(select(StrategyRun).order_by(desc(StrategyRun.run_at)).limit(limit))).scalars().all()
    logs = (await session.execute(select(SyncLog).order_by(desc(SyncLog.created_at)).limit(limit))).scalars().all()
    return {
        "strategy_runs": [_serialize_run(r, include_allocations=False) for r in runs],
        "sync_logs": [
            {
                "id": l.id,
                "created_at": l.created_at.isoformat(),
                "source": l.source,
                "status": l.status,
                "message": l.message,
            }
            for l in logs
        ],
    }


@router.post("/runs/execute-live")
async def trigger_live_execution(session: AsyncSession = Depends(get_db)) -> dict:
    from app.strategy.executor import strategy_executor

    try:
        run = await strategy_executor.run_strategy(session)
        return _serialize_run(run, include_allocations=True)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sync")
async def trigger_sync() -> dict:
    return await sync_account_and_market(source="MANUAL_SYNC")


@router.get("/settings")
async def get_settings_endpoint(session: AsyncSession = Depends(get_db)) -> dict:
    all_cfg = await get_all_settings(session)
    days_raw = all_cfg.get("schedule_days", "mon,thu")
    days_list = [d.strip().lower() for d in days_raw.split(",") if d.strip()]
    qt_status = await questrade_client.get_status(session)
    sched_status = trading_scheduler.get_status()
    return {
        "schedule_days": days_list,
        "schedule_time": all_cfg.get("schedule_time", "18:35"),
        "schedule_timezone": all_cfg.get("schedule_timezone", "America/New_York"),
        "auto_execute": all_cfg.get("auto_execute", "false").lower() == "true",
        "min_adj_usd": float(all_cfg.get("min_adj_usd", "2.50")),
        "questrade_account_id": all_cfg.get("questrade_account_id", ""),
        "questrade": qt_status,
        "scheduler": sched_status,
    }


@router.put("/settings")
async def update_settings_endpoint(
    req: SettingsUpdateRequest,
    session: AsyncSession = Depends(get_db),
) -> dict:
    if req.schedule_days is not None:
        cleaned = [d.strip().lower() for d in req.schedule_days if d.strip().lower() in VALID_DAYS]
        if not cleaned:
            raise HTTPException(status_code=422, detail="Select at least one valid weekday (mon..sun).")
        await set_setting(session, "schedule_days", ",".join(cleaned))

    if req.schedule_time is not None:
        parts = req.schedule_time.strip().split(":")
        if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
            raise HTTPException(status_code=422, detail="schedule_time must be HH:MM")
        hh, mm = int(parts[0]), int(parts[1])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise HTTPException(status_code=422, detail="schedule_time hour/minute out of range")
        await set_setting(session, "schedule_time", f"{hh:02d}:{mm:02d}")

    if req.schedule_timezone is not None:
        try:
            ZoneInfo(req.schedule_timezone.strip())
        except Exception as exc:
            raise HTTPException(status_code=422, detail="Invalid IANA timezone") from exc
        await set_setting(session, "schedule_timezone", req.schedule_timezone.strip())

    if req.auto_execute is not None:
        await set_setting(session, "auto_execute", "true" if req.auto_execute else "false")

    if req.min_adj_usd is not None:
        await set_setting(session, "min_adj_usd", f"{req.min_adj_usd:.2f}")

    if req.questrade_account_id is not None:
        await set_setting(session, "questrade_account_id", req.questrade_account_id.strip())

    token_verified = None
    if req.questrade_refresh_token is not None and req.questrade_refresh_token.strip():
        tok = req.questrade_refresh_token.strip()
        await set_setting(session, "questrade_refresh_token", tok)
        await set_setting(session, "questrade_access_token", "")
        await set_setting(session, "questrade_token_expires_at", "")
        await set_setting(session, "questrade_last_error", "")
        await session.commit()
        try:
            await questrade_client.refresh_access_token(override_token=tok)
            token_verified = True
        except QuestradeAuthError:
            token_verified = False
    else:
        await session.commit()

    # Immediately reschedule active APScheduler job
    days = await get_setting(session, "schedule_days", "mon,thu") or "mon,thu"
    time_hhmm = await get_setting(session, "schedule_time", "18:35") or "18:35"
    tz = await get_setting(session, "schedule_timezone", "America/New_York") or "America/New_York"
    trading_scheduler.reschedule_strategy(days, time_hhmm, tz)

    resp = await get_settings_endpoint(session)
    resp["token_verified"] = token_verified
    return resp
