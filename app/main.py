"""FastAPI application entrypoint, lifespan startup, and static dashboard mount."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uvicorn

from app.api.routes import auth_router, router as api_router
from app.database import async_session_factory, engine, get_setting, init_db
from app.questrade_client import questrade_client
from app.scheduler import sync_account_and_market, trading_scheduler
from app.settings import get_settings
from app.strategy.config import FRONTEND_DIR


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_db()

    async with async_session_factory() as session:
        days = await get_setting(session, "schedule_days", "mon,thu") or "mon,thu"
        time_hhmm = await get_setting(session, "schedule_time", "18:35") or "18:35"
        tz = await get_setting(session, "schedule_timezone", "America/New_York") or "America/New_York"

    trading_scheduler.start(days=days, time_hhmm=time_hhmm, tz=tz)
    launch_sync_task = asyncio.create_task(sync_account_and_market(source="LAUNCH"))
    try:
        yield
    finally:
        if not launch_sync_task.done():
            launch_sync_task.cancel()
            with suppress(asyncio.CancelledError):
                await launch_sync_task
        trading_scheduler.stop()
        await questrade_client.close()
        await engine.dispose()


app = FastAPI(
    title="Quant Trade — Equity Ranking & Questrade Execution",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(api_router)
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    cfg = get_settings()
    uvicorn.run("app.main:app", host=cfg.host, port=cfg.port, reload=False)
