"""Async SQLite database engine, ORM models, and default settings initialization."""
from __future__ import annotations

import asyncio
import hashlib
import secrets
import sys
from datetime import datetime, timezone
from typing import AsyncGenerator
from zoneinfo import ZoneInfo

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    event,
    func,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.settings import get_settings
from app.strategy.config import UNIVERSE_META_PATH


class Base(DeclarativeBase):
    pass


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CapitalSnapshot(Base):
    __tablename__ = "capital_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    source: Mapped[str] = mapped_column(String(32), default="HOURLY_SYNC")
    nav_usd: Mapped[float] = mapped_column(Float, default=0.0)
    nav_cad: Mapped[float] = mapped_column(Float, default=0.0)
    cash_usd: Mapped[float] = mapped_column(Float, default=0.0)
    sgov_value_usd: Mapped[float] = mapped_column(Float, default=0.0)
    equity_value_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cumulative_pnl_usd: Mapped[float] = mapped_column(Float, default=0.0)
    cumulative_return_pct: Mapped[float] = mapped_column(Float, default=0.0)
    open_positions_count: Mapped[int] = mapped_column(Integer, default=0)


class Position(Base):
    __tablename__ = "positions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(24), index=True)
    sector: Mapped[str] = mapped_column(String(64), default="Unknown")
    status: Mapped[str] = mapped_column(String(16), default="OPEN", index=True)
    buy_in_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    avg_entry_price: Mapped[float] = mapped_column(Float, default=0.0)
    total_shares_bought: Mapped[float] = mapped_column(Float, default=0.0)
    current_shares: Mapped[float] = mapped_column(Float, default=0.0)
    current_price: Mapped[float] = mapped_column(Float, default=0.0)
    market_value_usd: Mapped[float] = mapped_column(Float, default=0.0)
    unrealized_pnl_usd: Mapped[float] = mapped_column(Float, default=0.0)
    unrealized_pnl_pct: Mapped[float] = mapped_column(Float, default=0.0)
    sell_out_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    exit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    realized_pnl_usd: Mapped[float] = mapped_column(Float, default=0.0)
    realized_pnl_pct: Mapped[float] = mapped_column(Float, default=0.0)
    holding_days: Mapped[int] = mapped_column(Integer, default=0)
    active_tranche_weight: Mapped[float] = mapped_column(Float, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class Trade(Base):
    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_execution_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    questrade_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    symbol: Mapped[str] = mapped_column(String(24), index=True)
    action: Mapped[str] = mapped_column(String(16))
    quantity: Mapped[float] = mapped_column(Float, default=0.0)
    price: Mapped[float] = mapped_column(Float, default=0.0)
    total_usd: Mapped[float] = mapped_column(Float, default=0.0)
    commission: Mapped[float] = mapped_column(Float, default=0.0)
    executed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    source: Mapped[str] = mapped_column(String(32), default="SYNC")
    status: Mapped[str] = mapped_column(String(24), default="FILLED")


class StrategyRun(Base):
    __tablename__ = "strategy_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    signal_date: Mapped[str] = mapped_column(String(16), default="")
    status: Mapped[str] = mapped_column(String(24), default="EXECUTED")
    nav_usd: Mapped[float] = mapped_column(Float, default=0.0)
    conviction_equity_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    sgov_allocation_usd: Mapped[float] = mapped_column(Float, default=0.0)
    sgov_weight: Mapped[float] = mapped_column(Float, default=0.0)
    active_equity_count: Mapped[int] = mapped_column(Integer, default=0)
    orders_count: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    allocations: Mapped[list[TargetAllocation]] = relationship(
        back_populates="run", cascade="all, delete-orphan", lazy="selectin"
    )


class TargetAllocation(Base):
    __tablename__ = "target_allocations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("strategy_runs.id", ondelete="CASCADE"), index=True)
    rank: Mapped[int] = mapped_column(Integer, default=0)
    symbol: Mapped[str] = mapped_column(String(24), index=True)
    sector: Mapped[str] = mapped_column(String(64), default="Unknown")
    is_cash_etf: Mapped[bool] = mapped_column(Boolean, default=False)
    ensemble_score: Mapped[float] = mapped_column(Float, default=0.0)
    z_score: Mapped[float] = mapped_column(Float, default=0.0)
    target_weight: Mapped[float] = mapped_column(Float, default=0.0)
    target_usd: Mapped[float] = mapped_column(Float, default=0.0)
    target_shares: Mapped[float] = mapped_column(Float, default=0.0)
    current_usd: Mapped[float] = mapped_column(Float, default=0.0)
    current_shares: Mapped[float] = mapped_column(Float, default=0.0)
    ref_price: Mapped[float] = mapped_column(Float, default=0.0)
    delta_usd: Mapped[float] = mapped_column(Float, default=0.0)
    delta_shares: Mapped[float] = mapped_column(Float, default=0.0)
    action: Mapped[str] = mapped_column(String(16), default="HOLD")
    reason: Mapped[str] = mapped_column(String(64), default="")

    run: Mapped[StrategyRun] = relationship(back_populates="allocations")


class Tranche(Base):
    __tablename__ = "tranches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rebalance_idx: Mapped[int] = mapped_column(Integer, unique=True, index=True)
    signal_date: Mapped[str] = mapped_column(String(16), default="")
    positions_json: Mapped[str] = mapped_column(Text, default="[]")
    sgov_usd: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class SymbolCache(Base):
    __tablename__ = "symbol_cache"

    symbol: Mapped[str] = mapped_column(String(24), primary_key=True)
    questrade_symbol_id: Mapped[int] = mapped_column(Integer, index=True)
    currency: Mapped[str] = mapped_column(String(8), default="USD")
    listing_exchange: Mapped[str] = mapped_column(String(32), default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class SyncLog(Base):
    __tablename__ = "sync_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    source: Mapped[str] = mapped_column(String(32), default="HOURLY_SYNC")
    status: Mapped[str] = mapped_column(String(16), default="OK")
    message: Mapped[str] = mapped_column(Text, default="")


class UniverseSector(Base):
    __tablename__ = "universe_sectors"

    symbol: Mapped[str] = mapped_column(String(24), primary_key=True)
    gics_sector: Mapped[str] = mapped_column(String(64), default="Unknown")


_settings = get_settings()
_db_path = _settings.database_path
_db_path.parent.mkdir(parents=True, exist_ok=True)
_db_url = _settings.sqlite_url

engine = create_async_engine(_db_url, echo=False, future=True)


@event.listens_for(engine.sync_engine, "connect")
def _set_sqlite_pragma(dbapi_conn, _conn_record) -> None:
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=DELETE")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


async_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_factory() as session:
        yield session


async def get_setting(session: AsyncSession, key: str, default: str | None = None) -> str | None:
    row = await session.get(AppSetting, key)
    return row.value if row is not None else default


async def set_setting(session: AsyncSession, key: str, value: str) -> None:
    row = await session.get(AppSetting, key)
    if row is None:
        session.add(AppSetting(key=key, value=str(value)))
    else:
        row.value = str(value)
        row.updated_at = utc_now()


async def get_all_settings(session: AsyncSession) -> dict[str, str]:
    rows = (await session.execute(select(AppSetting))).scalars().all()
    return {r.key: r.value for r in rows}


async def get_sector_map(session: AsyncSession) -> dict[str, str]:
    rows = (await session.execute(select(UniverseSector.symbol, UniverseSector.gics_sector))).all()
    return {sym: sector for sym, sector in rows}


async def _ensure_universe_sectors_seeded() -> None:
    if not UNIVERSE_META_PATH.exists():
        return

    meta_sha256 = hashlib.sha256(UNIVERSE_META_PATH.read_bytes()).hexdigest()
    async with async_session_factory() as session:
        existing_count = (await session.execute(select(func.count(UniverseSector.symbol)))).scalar_one()
        stored_sha256 = await get_setting(session, "universe_sectors_sha256")
        if existing_count > 0 and stored_sha256 == meta_sha256:
            return

    settings = get_settings()
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "app.strategy.worker",
        "seed-sectors",
        "--db",
        str(settings.database_path.resolve()),
        "--parquet",
        str(UNIVERSE_META_PATH.resolve()),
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

    if proc.returncode != 0:
        stderr_text = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to seed universe_sectors (exit {proc.returncode}): {stderr_text}")

    async with async_session_factory() as session:
        await set_setting(session, "universe_sectors_sha256", meta_sha256)
        await session.commit()


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    settings = get_settings()
    async with async_session_factory() as session:
        defaults = {
            "schedule_days": "mon,thu",
            "schedule_time": "18:35",
            "schedule_timezone": "America/New_York",
            "auto_execute": "false",
            "min_adj_usd": "2.50",
            "rebalance_count": "0",
            "startup_date": datetime.now(ZoneInfo("America/New_York")).date().isoformat(),
            "auth_session_secret": secrets.token_hex(32),
        }

        for k, v in defaults.items():
            existing = await session.get(AppSetting, k)
            if existing is None:
                session.add(AppSetting(key=k, value=v))

        env_acc = settings.effective_account_id
        if env_acc:
            cur_acc = await get_setting(session, "questrade_account_id")
            seed_acc = await get_setting(session, "env_questrade_account_id_seed")
            if not cur_acc or seed_acc != env_acc:
                await set_setting(session, "questrade_account_id", env_acc)
                await set_setting(session, "env_questrade_account_id_seed", env_acc)

        env_tok = settings.effective_refresh_token
        if env_tok:
            cur_tok = await get_setting(session, "questrade_refresh_token")
            seed_tok = await get_setting(session, "env_iq_api_key_seed")
            if not cur_tok or seed_tok != env_tok:
                await set_setting(session, "questrade_refresh_token", env_tok)
                await set_setting(session, "env_iq_api_key_seed", env_tok)
                await set_setting(session, "questrade_access_token", "")
                await set_setting(session, "questrade_token_expires_at", "")
                await set_setting(session, "questrade_last_error", "")

        await session.commit()

    await _ensure_universe_sectors_seeded()
