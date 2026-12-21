"""Resend email notifier for completed strategy runs."""
from __future__ import annotations

from datetime import date
import html

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import DailySuggestion, StrategyRun, SyncLog, get_setting
from app.settings import get_settings

RESEND_API_URL = "https://api.resend.com/emails"


def _collect_items(rows: list[DailySuggestion]) -> list[dict]:
    items: list[dict] = []
    for s in rows:
        shares = max(0, int(s.target_shares) - int(s.filled_shares))
        if shares <= 0:
            continue
        ref_price = float(s.ref_price or 0.0)
        amount_usd = (
            round(shares * ref_price, 2)
            if s.filled_shares > 0
            else round(float(s.target_usd or shares * ref_price), 2)
        )
        items.append(
            {
                "symbol": s.symbol,
                "shares": shares,
                "ref_price": ref_price,
                "amount_usd": amount_usd,
            }
        )
    return items


def _build_email_content(
    valid_for_date: date,
    run: StrategyRun,
    buy_items: list[dict],
    sell_items: list[dict],
) -> tuple[str, str, str]:
    date_str = valid_for_date.isoformat()
    notes = (run.notes or "").strip()

    if not buy_items and not sell_items:
        subject = f"Quant Trade: No trades for {date_str}"
        text_lines = [
            f"Strategy Run #{run.id} has finished.",
            f"No BUY or SELL suggestions are planned for the next trading session ({date_str}).",
        ]
        if notes:
            text_lines.extend(["", f"Notes: {notes}"])
        notes_html = (
            f"<p><strong>Notes:</strong> {html.escape(notes)}</p>" if notes else ""
        )
        html_body = (
            f"<h2>Quant Trade — Strategy Run #{run.id}</h2>"
            f"<p>No BUY or SELL suggestions are planned for the next trading session "
            f"(<strong>{html.escape(date_str)}</strong>).</p>"
            f"{notes_html}"
        )
        return subject, "\n".join(text_lines), html_body

    subject = (
        f"Quant Trade: Trades planned for {date_str} "
        f"({len(buy_items)} BUY, {len(sell_items)} SELL)"
    )
    text_lines = [
        f"Strategy Run #{run.id} has finished.",
        f"There will be trades planned for the next trading session ({date_str}).",
    ]
    html_sections = [
        f"<h2>Quant Trade — Strategy Run #{run.id}</h2>",
        f"<p>There will be trades planned for the next trading session "
        f"(<strong>{html.escape(date_str)}</strong>).</p>",
    ]

    for label, items in (("BUY", buy_items), ("SELL", sell_items)):
        if not items:
            continue
        total_usd = sum(item["amount_usd"] for item in items)
        text_lines.extend(["", f"{label} Suggestions ({len(items)} | Total: ${total_usd:,.2f}):"])
        rows_html = []
        for item in items:
            text_lines.append(
                f"  - {item['symbol']}: {item['shares']} sh @ ${item['ref_price']:,.2f} "
                f"(Est. ${item['amount_usd']:,.2f})"
            )
            rows_html.append(
                "<tr>"
                f"<td style=\"padding:6px 10px;border:1px solid #ddd;\"><strong>{html.escape(item['symbol'])}</strong></td>"
                f"<td style=\"padding:6px 10px;border:1px solid #ddd;text-align:right;\">{item['shares']}</td>"
                f"<td style=\"padding:6px 10px;border:1px solid #ddd;text-align:right;\">${item['ref_price']:,.2f}</td>"
                f"<td style=\"padding:6px 10px;border:1px solid #ddd;text-align:right;\">${item['amount_usd']:,.2f}</td>"
                "</tr>"
            )
        html_sections.append(
            f"<h3>{label} Suggestions ({len(items)} &mdash; Total: ${total_usd:,.2f})</h3>"
            "<table style=\"border-collapse:collapse;font-family:sans-serif;font-size:14px;\">"
            "<thead><tr>"
            "<th style=\"padding:6px 10px;border:1px solid #ddd;text-align:left;\">Symbol</th>"
            "<th style=\"padding:6px 10px;border:1px solid #ddd;text-align:right;\">Shares</th>"
            "<th style=\"padding:6px 10px;border:1px solid #ddd;text-align:right;\">Ref Price</th>"
            "<th style=\"padding:6px 10px;border:1px solid #ddd;text-align:right;\">Est. USD</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
        )

    if notes:
        text_lines.extend(["", f"Notes: {notes}"])
        html_sections.append(f"<p><strong>Notes:</strong> {html.escape(notes)}</p>")

    return subject, "\n".join(text_lines), "\n".join(html_sections)


async def send_strategy_notification(
    session: AsyncSession,
    run: StrategyRun,
    valid_for_date: date,
) -> bool:
    """Send a Resend email summarizing the completed strategy run suggestions.

    Never raises so notification issues cannot fail a completed strategy run.
    """
    try:
        enabled_raw = await get_setting(session, "notification_email_enabled", "false")
        if (enabled_raw or "false").strip().lower() != "true":
            return False

        to_email = (await get_setting(session, "notification_email", "") or "").strip()
        if not to_email:
            return False

        settings = get_settings()
        api_key = settings.effective_resend_api_key
        if not api_key:
            session.add(
                SyncLog(
                    source="EMAIL_NOTIFY",
                    status="ERROR",
                    message=f"Run #{run.id} | RESEND_API_KEY is not configured in .env.",
                )
            )
            await session.commit()
            return False

        buy_rows = (
            await session.execute(
                select(DailySuggestion)
                .where(
                    DailySuggestion.side == "BUY",
                    DailySuggestion.valid_for_date == valid_for_date,
                    DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
                )
                .order_by(DailySuggestion.id.asc())
            )
        ).scalars().all()
        sell_rows = (
            await session.execute(
                select(DailySuggestion)
                .where(
                    DailySuggestion.side == "SELL",
                    DailySuggestion.status.in_(["PENDING", "PARTIAL"]),
                )
                .order_by(DailySuggestion.id.asc())
            )
        ).scalars().all()

        buy_items = _collect_items(list(buy_rows))
        sell_items = _collect_items(list(sell_rows))
        subject, text_body, html_body = _build_email_content(
            valid_for_date, run, buy_items, sell_items
        )

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                RESEND_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "from": settings.effective_resend_from_email,
                    "to": [to_email],
                    "subject": subject,
                    "text": text_body,
                    "html": html_body,
                },
            )

        if 200 <= resp.status_code < 300:
            session.add(
                SyncLog(
                    source="EMAIL_NOTIFY",
                    status="OK",
                    message=(
                        f"Run #{run.id} | Sent to {to_email} "
                        f"({len(buy_items)} BUY, {len(sell_items)} SELL)"
                    ),
                )
            )
            await session.commit()
            return True

        session.add(
            SyncLog(
                source="EMAIL_NOTIFY",
                status="ERROR",
                message=f"Run #{run.id} | Resend API error ({resp.status_code}): {resp.text[:200]}",
            )
        )
        await session.commit()
        return False
    except Exception as exc:
        await session.rollback()
        try:
            session.add(
                SyncLog(
                    source="EMAIL_NOTIFY",
                    status="ERROR",
                    message=f"Run #{run.id} | {type(exc).__name__}: {exc}",
                )
            )
            await session.commit()
        except Exception:
            await session.rollback()
        return False
