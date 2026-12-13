"""Questrade REST API client with single-use OAuth2 refresh-token rotation persisted in SQLite."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import SymbolCache, async_session_factory, get_setting, set_setting

OAUTH_TOKEN_URL = "https://login.questrade.com/oauth2/token"


class QuestradeAuthError(RuntimeError):
    pass


class QuestradeAPIError(RuntimeError):
    pass


class QuestradeClient:
    def __init__(self) -> None:
        self._client = httpx.AsyncClient(timeout=20.0)
        self._auth_lock = asyncio.Lock()
        self._last_error: str | None = None

    async def close(self) -> None:
        await self._client.aclose()

    async def refresh_access_token(self, override_token: str | None = None) -> dict[str, Any]:
        """Redeem single-use refresh token and immediately persist rotated tokens to SQLite."""
        async with self._auth_lock:
            async with async_session_factory() as session:
                token = (override_token or await get_setting(session, "questrade_refresh_token") or "").strip()
                if not token:
                    self._last_error = "No Questrade refresh token configured."
                    raise QuestradeAuthError(self._last_error)

                resp = await self._client.post(
                    OAUTH_TOKEN_URL,
                    params={"grant_type": "refresh_token", "refresh_token": token},
                )
                if resp.status_code != 200:
                    self._last_error = f"OAuth2 refresh failed ({resp.status_code}): {resp.text[:200]}"
                    await set_setting(session, "questrade_last_error", self._last_error)
                    await session.commit()
                    raise QuestradeAuthError(self._last_error)

                data = resp.json()
                new_refresh = str(data.get("refresh_token", "")).strip()
                access_token = str(data.get("access_token", "")).strip()
                api_server = str(data.get("api_server", "")).strip()
                expires_in = int(data.get("expires_in", 1800))
                expires_at = (datetime.now(timezone.utc) + timedelta(seconds=expires_in)).isoformat()

                if new_refresh:
                    await set_setting(session, "questrade_refresh_token", new_refresh)
                if access_token:
                    await set_setting(session, "questrade_access_token", access_token)
                if api_server:
                    await set_setting(session, "questrade_api_server", api_server)
                await set_setting(session, "questrade_token_expires_at", expires_at)
                await set_setting(session, "questrade_last_error", "")
                await session.commit()
                self._last_error = None
                return data

    async def _get_valid_auth(self) -> tuple[str, str]:
        async with async_session_factory() as session:
            access_token = (await get_setting(session, "questrade_access_token") or "").strip()
            api_server = (await get_setting(session, "questrade_api_server") or "").strip()
            exp_raw = (await get_setting(session, "questrade_token_expires_at") or "").strip()

        needs_refresh = not (access_token and api_server and exp_raw)
        if not needs_refresh:
            try:
                exp_dt = datetime.fromisoformat(exp_raw)
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                if exp_dt <= datetime.now(timezone.utc) + timedelta(seconds=60):
                    needs_refresh = True
            except ValueError:
                needs_refresh = True

        if needs_refresh:
            data = await self.refresh_access_token()
            access_token = str(data["access_token"]).strip()
            api_server = str(data["api_server"]).strip()
        return access_token, api_server

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        access_token, api_server = await self._get_valid_auth()
        url = f"{api_server.rstrip('/')}{path}"
        headers = {"Authorization": f"Bearer {access_token}"}

        resp = await self._client.request(method, url, headers=headers, **kwargs)
        if resp.status_code == 401:
            data = await self.refresh_access_token()
            access_token = str(data["access_token"]).strip()
            api_server = str(data["api_server"]).strip()
            url = f"{api_server.rstrip('/')}{path}"
            headers = {"Authorization": f"Bearer {access_token}"}
            resp = await self._client.request(method, url, headers=headers, **kwargs)

        if resp.status_code >= 400:
            self._last_error = f"Questrade {method} {path} -> {resp.status_code}: {resp.text[:200]}"
            raise QuestradeAPIError(self._last_error)

        self._last_error = None
        return resp.json()

    async def get_accounts(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/v1/accounts")
        return list(data.get("accounts", []))

    async def get_balances(self, account_id: str) -> dict[str, Any]:
        return await self._request("GET", f"/v1/accounts/{account_id}/balances")

    async def get_positions(self, account_id: str) -> list[dict[str, Any]]:
        data = await self._request("GET", f"/v1/accounts/{account_id}/positions")
        return list(data.get("positions", []))

    async def get_orders(
        self,
        account_id: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if start_time:
            params["startTime"] = start_time.isoformat()
        if end_time:
            params["endTime"] = end_time.isoformat()
        data = await self._request("GET", f"/v1/accounts/{account_id}/orders", params=params)
        return list(data.get("orders", []))

    async def get_executions(
        self,
        account_id: str,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if start_time:
            params["startTime"] = start_time.isoformat()
        if end_time:
            params["endTime"] = end_time.isoformat()
        data = await self._request("GET", f"/v1/accounts/{account_id}/executions", params=params)
        return list(data.get("executions", []))

    async def search_symbol(self, symbol: str) -> dict[str, Any] | None:
        data = await self._request("GET", "/v1/symbols/search", params={"prefix": symbol})
        candidates = data.get("symbols", [])
        sym_up = symbol.upper()
        exact = [c for c in candidates if str(c.get("symbol", "")).upper() == sym_up]
        usd_exact = [c for c in exact if str(c.get("currency", "")).upper() == "USD"]
        return (usd_exact or exact or candidates or [None])[0]

    async def resolve_symbol_ids(self, session: AsyncSession, symbols: list[str]) -> dict[str, int]:
        clean = sorted({s.strip().upper() for s in symbols if s and s.strip()})
        if not clean:
            return {}
        cached_rows = (
            await session.execute(select(SymbolCache).where(SymbolCache.symbol.in_(clean)))
        ).scalars().all()
        resolved = {r.symbol: int(r.questrade_symbol_id) for r in cached_rows}

        for sym in clean:
            if sym in resolved:
                continue
            try:
                hit = await self.search_symbol(sym)
                if hit and hit.get("symbolId"):
                    sid = int(hit["symbolId"])
                    resolved[sym] = sid
                    session.add(
                        SymbolCache(
                            symbol=sym,
                            questrade_symbol_id=sid,
                            currency=str(hit.get("currency", "USD")),
                            listing_exchange=str(hit.get("listingExchange", "")),
                        )
                    )
            except Exception:
                continue
        await session.flush()
        return resolved

    async def get_quotes(self, symbol_ids: list[int]) -> dict[int, dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        uniq = sorted({int(sid) for sid in symbol_ids if sid})
        for i in range(0, len(uniq), 50):
            chunk = uniq[i : i + 50]
            ids_str = ",".join(str(x) for x in chunk)
            data = await self._request("GET", "/v1/markets/quotes", params={"ids": ids_str})
            for q in data.get("quotes", []):
                if q.get("symbolId"):
                    out[int(q["symbolId"])] = q
        return out

    async def get_candles(
        self,
        symbol_id: int,
        start_time: datetime,
        end_time: datetime,
        interval: str = "OneDay",
    ) -> list[dict[str, Any]]:
        data = await self._request(
            "GET",
            f"/v1/markets/candles/{symbol_id}",
            params={
                "startTime": start_time.isoformat(),
                "endTime": end_time.isoformat(),
                "interval": interval,
            },
        )
        return list(data.get("candles", []))

    async def place_order(
        self,
        account_id: str,
        symbol_id: int,
        quantity: float,
        action: str,
        order_type: str = "Market",
        limit_price: float | None = None,
        time_in_force: str = "Day",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "accountNumber": account_id,
            "symbolId": int(symbol_id),
            "quantity": round(float(quantity), 4),
            "action": "Buy" if action.upper() == "BUY" else "Sell",
            "orderType": order_type,
            "timeInForce": time_in_force,
            "primaryRoute": "AUTO",
            "secondaryRoute": "AUTO",
        }
        if order_type == "Limit" and limit_price is not None:
            payload["limitPrice"] = round(float(limit_price), 2)
        return await self._request("POST", f"/v1/accounts/{account_id}/orders", json=payload)

    async def get_status(self, session: AsyncSession) -> dict[str, Any]:
        tok = (await get_setting(session, "questrade_refresh_token") or "").strip()
        acc = (await get_setting(session, "questrade_account_id") or "").strip()
        srv = (await get_setting(session, "questrade_api_server") or "").strip()
        exp = (await get_setting(session, "questrade_token_expires_at") or "").strip()
        err = (await get_setting(session, "questrade_last_error") or "").strip() or self._last_error
        access = (await get_setting(session, "questrade_access_token") or "").strip()
        connected = bool(tok and acc and access and not err)
        return {
            "connected": connected,
            "has_refresh_token": bool(tok),
            "account_id": acc,
            "api_server": srv,
            "token_expires_at": exp or None,
            "last_error": err or None,
        }


questrade_client = QuestradeClient()
