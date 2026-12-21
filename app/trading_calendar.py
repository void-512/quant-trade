"""NYSE (XNYS) trading calendar utilities for 40-trading-day lot tracking."""
from __future__ import annotations

from array import array
from bisect import bisect_left
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")
MARKET_CLOSE_TIME = time(16, 0)
WEEKDAY_MAP = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}

_MIN_PRECOMPUTED_YEAR = 2015
_MAX_PRECOMPUTED_YEAR = 2035
_SPECIAL_CLOSURES = frozenset({date(2018, 12, 5), date(2025, 1, 9)})


def _easter_sunday(year: int) -> date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, 12, 31) if month == 12 else date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


@lru_cache(maxsize=32)
def _nyse_holidays(year: int) -> frozenset[date]:
    hols = {
        _nth_weekday(year, 1, 0, 3),                   # MLK Jr. Day
        _nth_weekday(year, 2, 0, 3),                   # Presidents' Day
        _easter_sunday(year) - timedelta(days=2),      # Good Friday
        _last_weekday(year, 5, 0),                     # Memorial Day
        _observed(date(year, 7, 4)),                   # Independence Day
        _nth_weekday(year, 9, 0, 1),                   # Labor Day
        _nth_weekday(year, 11, 3, 4),                  # Thanksgiving Day
        _observed(date(year, 12, 25)),                 # Christmas Day
    }
    # NYSE Rule 7.2: New Year's Day on Saturday is not observed on Dec 31.
    jan1 = date(year, 1, 1)
    if jan1.weekday() == 6:
        hols.add(jan1 + timedelta(days=1))
    elif jan1.weekday() < 5:
        hols.add(jan1)
    if year >= 2022:
        hols.add(_observed(date(year, 6, 19)))         # Juneteenth
    for d in _SPECIAL_CLOSURES:
        if d.year == year:
            hols.add(d)
    return frozenset(hols)


def _is_nyse_session(d: date) -> bool:
    return d.weekday() < 5 and d not in _nyse_holidays(d.year)


def _build_session_ordinals() -> array:
    start_ord = date(_MIN_PRECOMPUTED_YEAR, 1, 1).toordinal()
    end_ord = date(_MAX_PRECOMPUTED_YEAR, 12, 31).toordinal()
    hol_ords: set[int] = set()
    for yr in range(_MIN_PRECOMPUTED_YEAR, _MAX_PRECOMPUTED_YEAR + 1):
        for hd in _nyse_holidays(yr):
            hol_ords.add(hd.toordinal())
    ords = array("i")
    for o in range(start_ord, end_ord + 1):
        if date.fromordinal(o).weekday() < 5 and o not in hol_ords:
            ords.append(o)
    return ords


_SESSION_ORDINALS = _build_session_ordinals()
_MIN_SESSION_ORD = _SESSION_ORDINALS[0]
_MAX_SESSION_ORD = _SESSION_ORDINALS[-1]


def current_et_now() -> datetime:
    return datetime.now(NY_TZ)


def _next_session_on_or_after(d: date) -> date:
    o = d.toordinal()
    if _MIN_SESSION_ORD <= o <= _MAX_SESSION_ORD:
        return date.fromordinal(_SESSION_ORDINALS[bisect_left(_SESSION_ORDINALS, o)])
    cur = d
    while not _is_nyse_session(cur):
        cur += timedelta(days=1)
    return cur


def resolve_valid_trading_date(now_et: datetime | None = None) -> date:
    """Return today's XNYS session if before 16:00 ET on a session day, else the next session."""
    if now_et is None:
        dt = current_et_now()
    elif now_et.tzinfo is None:
        dt = now_et.replace(tzinfo=NY_TZ)
    else:
        dt = now_et.astimezone(NY_TZ)

    today = dt.date()
    today_ord = today.toordinal()
    if _MIN_SESSION_ORD <= today_ord <= _MAX_SESSION_ORD:
        idx = bisect_left(_SESSION_ORDINALS, today_ord)
        if _SESSION_ORDINALS[idx] == today_ord:
            if dt.time() < MARKET_CLOSE_TIME:
                return today
            if idx + 1 < len(_SESSION_ORDINALS):
                return date.fromordinal(_SESSION_ORDINALS[idx + 1])
            return _next_session_on_or_after(today + timedelta(days=1))
        return date.fromordinal(_SESSION_ORDINALS[idx])

    if _is_nyse_session(today):
        if dt.time() < MARKET_CLOSE_TIME:
            return today
        return _next_session_on_or_after(today + timedelta(days=1))
    return _next_session_on_or_after(today)


def add_trading_days(start_date: date, n: int = 40) -> date:
    """Return the exact n-th XNYS session date after start_date."""
    start_ord = start_date.toordinal()
    if _MIN_SESSION_ORD <= start_ord <= _MAX_SESSION_ORD:
        idx = bisect_left(_SESSION_ORDINALS, start_ord)
        target_idx = idx + n
        if 0 <= target_idx < len(_SESSION_ORDINALS):
            return date.fromordinal(_SESSION_ORDINALS[target_idx])

    cur = _next_session_on_or_after(start_date)
    step = 1 if n >= 0 else -1
    remaining = abs(n)
    while remaining > 0:
        cur += timedelta(days=step)
        if _is_nyse_session(cur):
            remaining -= 1
    return cur


def is_trading_day(d: date) -> bool:
    """Return True if d is an XNYS trading session."""
    return _is_nyse_session(d)


def parse_schedule_weekdays(days: str) -> frozenset[int]:
    """Parse a comma-separated weekday list (mon..sun) into Python weekday ints."""
    return frozenset(
        WEEKDAY_MAP[part]
        for raw in days.split(",")
        if (part := raw.strip().lower()) in WEEKDAY_MAP
    )


def should_run_strategy_on_date(
    today: date,
    scheduled_weekdays: set[int] | frozenset[int],
) -> tuple[bool, str]:
    """Run on scheduled NYSE sessions, rolling missed weekday holidays to the next session."""
    if not _is_nyse_session(today):
        return False, f"NYSE closed on {today.isoformat()}"
    if today.weekday() in scheduled_weekdays:
        return True, "scheduled"

    cur = today - timedelta(days=1)
    while not _is_nyse_session(cur):
        if cur.weekday() < 5 and cur.weekday() in scheduled_weekdays:
            return True, f"makeup for holiday {cur.isoformat()}"
        cur -= timedelta(days=1)
    return False, "not scheduled"


def next_strategy_run_at(
    now: datetime,
    scheduled_weekdays: set[int] | frozenset[int],
    hour: int,
    minute: int,
    tz: str | ZoneInfo,
) -> datetime | None:
    """Return the next effective strategy run timestamp after now."""
    if not scheduled_weekdays:
        return None
    zone = ZoneInfo(tz) if isinstance(tz, str) else tz
    local_now = now.astimezone(zone)
    for offset in range(32):
        d = local_now.date() + timedelta(days=offset)
        candidate = datetime.combine(d, time(hour, minute), tzinfo=zone)
        if candidate <= local_now:
            continue
        should_run, _ = should_run_strategy_on_date(d, scheduled_weekdays)
        if should_run:
            return candidate
    return None


def trading_days_between(start_date: date, end_date: date) -> int:
    """Return the number of XNYS sessions from start_date to end_date."""
    start_ord = start_date.toordinal()
    end_ord = end_date.toordinal()
    if _MIN_SESSION_ORD <= start_ord <= _MAX_SESSION_ORD and _MIN_SESSION_ORD <= end_ord <= _MAX_SESSION_ORD:
        return bisect_left(_SESSION_ORDINALS, end_ord) - bisect_left(_SESSION_ORDINALS, start_ord)

    if start_ord == end_ord:
        return 0
    sign = 1 if end_ord > start_ord else -1
    lo, hi = (start_ord, end_ord) if sign > 0 else (end_ord, start_ord)
    count = 0
    for o in range(lo, hi):
        if _is_nyse_session(date.fromordinal(o)):
            count += 1
    return sign * count
