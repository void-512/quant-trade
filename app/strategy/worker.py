"""Short-lived subprocess worker for sector seeding and ML strategy inference."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import traceback
from pathlib import Path


def _seed_sectors(db_path: Path, parquet_path: Path) -> int:
    """Read symbol -> gics_sector from parquet via pyarrow and upsert into SQLite."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["symbol", "gics_sector"])
    symbols = table.column("symbol").to_pylist()
    sectors = table.column("gics_sector").to_pylist()

    sector_map: dict[str, str] = {}
    for raw_sym, raw_sec in zip(symbols, sectors):
        if raw_sym is None:
            continue
        sym = str(raw_sym).strip().upper()
        if not sym:
            continue
        sec_str = str(raw_sec).strip() if raw_sec is not None else ""
        sector_map[sym] = sec_str or "Unknown"

    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS universe_sectors ("
            "symbol VARCHAR(24) NOT NULL PRIMARY KEY, "
            "gics_sector VARCHAR(64) NOT NULL)"
        )
        with conn:
            conn.execute("DELETE FROM universe_sectors")
            conn.executemany(
                "INSERT INTO universe_sectors (symbol, gics_sector) VALUES (?, ?)",
                list(sector_map.items()),
            )
    finally:
        conn.close()
    return 0


def _run_inference(input_path: Path, output_path: Path) -> int:
    """Execute feature preparation, ensemble scoring, and rebalance planning in isolation."""
    try:
        import asyncio
        from datetime import date, datetime

        import numpy as np
        import pandas as pd

        from app.strategy.config import TRADABLE_UNIVERSE_PATH
        from app.strategy.features import fetch_finra_short_vol, prepare_inference_panel
        from app.strategy.inference import EnsembleInferenceEngine
        from app.strategy.portfolio import compute_rebalance_plan

        with open(input_path, encoding="utf-8") as f:
            payload = json.load(f)

        trad_uni = pd.read_parquet(TRADABLE_UNIVERSE_PATH)
        q_syms = trad_uni[trad_uni["is_questrade_elig"].fillna(False)]["symbol"].astype(str).tolist()
        finra_df = asyncio.run(fetch_finra_short_vol(q_syms))

        panel = prepare_inference_panel(
            live_quotes=payload["live_prices"] or None,
            finra_df=finra_df,
            target_date=date.fromisoformat(payload["exec_date"]),
        )
        engine = EnsembleInferenceEngine()
        scores_df = engine.score_panel(panel, latest_only=True)

        plan = compute_rebalance_plan(
            scores_df=scores_df,
            tradable_uni_df=trad_uni,
            cfg=payload["cfg"],
            active_tranches=payload["active_tranches"],
            rebalance_count=payload["rebalance_count"],
            nav_usd=payload["nav_usd"],
            current_positions_usd=payload["current_positions_usd"],
            current_shares=payload["current_shares"],
            live_prices=payload["live_prices"],
            min_order_usd=payload["min_order_usd"],
        )

        def _json_default(obj: object) -> object:
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, (date, datetime)):
                return obj.isoformat()
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"ok": True, "plan": plan}, f, default=_json_default)
        return 0
    except Exception as exc:
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                    f,
                )
        except Exception:
            pass
        traceback.print_exc(file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quant-trade isolated strategy worker.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed_parser = subparsers.add_parser("seed-sectors", help="Seed universe_sectors from parquet.")
    seed_parser.add_argument("--db", type=Path, required=True)
    seed_parser.add_argument("--parquet", type=Path, required=True)

    infer_parser = subparsers.add_parser("run-inference", help="Run ML inference and rebalance plan.")
    infer_parser.add_argument("--input", type=Path, required=True)
    infer_parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "seed-sectors":
        return _seed_sectors(args.db, args.parquet)
    if args.command == "run-inference":
        return _run_inference(args.input, args.output)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
