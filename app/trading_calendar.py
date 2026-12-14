"""NYSE (XNYS) trading calendar utilities for 40-trading-day lot tracking."""
from __future__ import annotations

from datetime import date, datetime, time
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
MARKET_CLOSE_TIME = time(16, 0)


@lru_cache(maxsize=1)
def get_nyse_calendar() -> xcals.ExchangeCalendar:
    return xcals.get_calendar("XNYS")


def current_et_now() -> datetime:
    return datetime.now(NY_TZ)


def resolve_valid_trading_date(now_et: datetime | None = None) -> date:
    """Return today's XNYS session if before 16:00 ET on a session day, else the next session."""
    if now_et is None:
        dt = current_et_now()
    elif now_et.tzinfo is None:
        dt = now_et.replace(tzinfo=NY_TZ)
    else:
        dt = now_et.astimezone(NY_TZ)

    today = dt.date()
    ts = pd.Timestamp(today)
    cal = get_nyse_calendar()

    if cal.is_session(ts):
        if dt.time() < MARKET_CLOSE_TIME:
            return today
        return cal.next_session(ts).date()

    return cal.date_to_session(ts, direction="next").date()


def add_trading_days(start_date: date, n: int = 40) -> date:
    """Return the exact n-th XNYS session date after start_date."""
    cal = get_nyse_calendar()
    session = cal.date_to_session(pd.Timestamp(start_date), direction="next")
    return cal.session_offset(session, n).date()


def trading_days_between(start_date: date, end_date: date) -> int:
    """Return the number of XNYS sessions from start_date to end_date."""
    cal = get_nyse_calendar()
    start_idx = cal.sessions.searchsorted(pd.Timestamp(start_date), side="left")
    end_idx = cal.sessions.searchsorted(pd.Timestamp(end_date), side="left")
    return int(end_idx - start_idx)
