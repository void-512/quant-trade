"""Cookie-based dashboard authentication using LOGIN_PWD from .env."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_auth_secret_version, get_db, get_setting, set_setting
from app.settings import get_settings

SESSION_COOKIE_NAME = "qt_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days

_signing_key_cache: tuple[str, int, bytes] | None = None


async def _get_signing_key(session: AsyncSession) -> bytes | None:
    global _signing_key_cache
    pwd = get_settings().effective_login_pwd
    if not pwd:
        return None
    ver = get_auth_secret_version()
    if _signing_key_cache is not None and _signing_key_cache[0] == pwd and _signing_key_cache[1] == ver:
        return _signing_key_cache[2]

    secret = (await get_setting(session, "auth_session_secret") or "").strip()
    if not secret:
        secret = secrets.token_hex(32)
        await set_setting(session, "auth_session_secret", secret)
        await session.commit()
        ver = get_auth_secret_version()
    key = hashlib.sha256(f"qt-dashboard-session:{pwd}:{secret}".encode("utf-8")).digest()
    _signing_key_cache = (pwd, ver, key)
    return key


async def create_session_token(session: AsyncSession) -> str:
    key = await _get_signing_key(session)
    if key is None:
        raise RuntimeError("LOGIN_PWD is not configured")
    payload = f"{int(time.time()) + SESSION_TTL_SECONDS}.{secrets.token_hex(16)}"
    sig = hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


async def verify_session_token(session: AsyncSession, token: str | None) -> bool:
    if not token:
        return False
    parts = token.split(".")
    if len(parts) != 3:
        return False
    exp_s, nonce, sig = parts
    try:
        exp_ts = int(exp_s)
    except ValueError:
        return False
    if exp_ts <= int(time.time()):
        return False
    key = await _get_signing_key(session)
    if key is None:
        return False
    payload = f"{exp_s}.{nonce}"
    expected_sig = hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def verify_password(password: str) -> bool:
    expected = get_settings().effective_login_pwd
    if not expected:
        return False
    return hmac.compare_digest(password, expected)


def is_secure_request(request: Request) -> bool:
    return (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").lower() == "https"
    )


async def require_auth(request: Request, session: AsyncSession = Depends(get_db)) -> None:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not await verify_session_token(session, token):
        raise HTTPException(status_code=401, detail="Authentication required")
