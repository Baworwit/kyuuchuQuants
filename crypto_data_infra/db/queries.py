"""
db/queries.py — Data query utilities for research (Phase 2)
Returns pandas DataFrames ready for vectorbt / analysis.
"""
import logging
from datetime import datetime, timezone

import pandas as pd

from db.connection import get_pool

logger = logging.getLogger(__name__)


async def get_ohlcv(symbol: str, timeframe: str,
                    start: datetime | str | None = None,
                    end: datetime | str | None = None,
                    exchange: str = "binance") -> pd.DataFrame:
    """
    Fetch OHLCV data as a DatetimeIndex DataFrame.

    Returns columns: open, high, low, close, volume
    Index: time (UTC, tz-aware)

    Usage:
        df = await get_ohlcv("BTC/USDT", "4h", start="2025-01-01")
    """
    pool = await get_pool()

    conditions = ["exchange = $1", "symbol = $2", "timeframe = $3"]
    params: list = [exchange, symbol, timeframe]

    if start:
        if isinstance(start, str):
            start = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        params.append(start)
        conditions.append(f"time >= ${len(params)}")

    if end:
        if isinstance(end, str):
            end = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
        params.append(end)
        conditions.append(f"time <= ${len(params)}")

    where = " AND ".join(conditions)
    query = f"""
        SELECT time, open, high, low, close, volume
        FROM ohlcv
        WHERE {where}
        ORDER BY time ASC
    """

    async with pool.acquire() as conn:
        rows = await conn.fetch(query, *params)

    if not rows:
        logger.warning(f"No OHLCV data for {symbol} {timeframe}")
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    df = pd.DataFrame([dict(r) for r in rows])
    df.set_index("time", inplace=True)
    df.index = pd.DatetimeIndex(df.index, tz="UTC")
    return df


async def get_spread_stats(symbol: str,
                           start: datetime | str | None = None,
                           end: datetime | str | None = None,
                           exchange: str = "binance") -> pd.DataFrame:
    """
    Fetch hourly spread statistics from the continuous aggregate.
    Useful for transaction cost modeling in Phase 2.

    Returns columns: avg_spread, max_spread, min_spread, avg_depth
    """
    pool = await get_pool()

    conditions = ["exchange = $1", "symbol = $2"]
    params: list = [exchange, symbol]

    if start:
        if isinstance(start, str):
            start = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        params.append(start)
        conditions.append(f"bucket >= ${len(params)}")

    if end:
        if isinstance(end, str):
            end = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
        params.append(end)
        conditions.append(f"bucket <= ${len(params)}")

    where = " AND ".join(conditions)
    query = f"""
        SELECT bucket AS time, avg_spread, max_spread, min_spread, avg_depth
        FROM spread_1h_agg
        WHERE {where}
        ORDER BY bucket ASC
    """

    async with pool.acquire() as conn:
        rows = await conn.fetch(query, *params)

    if not rows:
        logger.warning(f"No spread data for {symbol}")
        return pd.DataFrame(
            columns=["avg_spread", "max_spread", "min_spread", "avg_depth"])

    df = pd.DataFrame([dict(r) for r in rows])
    df.set_index("time", inplace=True)
    df.index = pd.DatetimeIndex(df.index, tz="UTC")
    return df


async def get_data_quality_summary(exchange: str = "binance") -> pd.DataFrame:
    """Get summary of unresolved data quality issues."""
    pool = await get_pool()

    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT symbol, issue_type, COUNT(*) as count,
                   MIN(time) as first_seen, MAX(time) as last_seen
            FROM data_quality_log
            WHERE exchange = $1 AND resolved = FALSE
            GROUP BY symbol, issue_type
            ORDER BY count DESC
        """, exchange)

    if not rows:
        return pd.DataFrame(
            columns=["symbol", "issue_type", "count", "first_seen", "last_seen"])

    return pd.DataFrame([dict(r) for r in rows])


async def get_coverage_report(exchange: str = "binance") -> pd.DataFrame:
    """
    Check data coverage: row counts, date ranges, and gap count per symbol/timeframe.
    Essential to verify data readiness before starting Phase 2 research.
    """
    pool = await get_pool()

    async with pool.acquire() as conn:
        rows = await conn.fetch("""
            SELECT symbol, timeframe,
                   COUNT(*) as row_count,
                   MIN(time) as first_candle,
                   MAX(time) as last_candle,
                   EXTRACT(EPOCH FROM (MAX(time) - MIN(time))) /
                       CASE timeframe
                           WHEN '1m' THEN 60
                           WHEN '5m' THEN 300
                           WHEN '15m' THEN 900
                           WHEN '1h' THEN 3600
                           WHEN '4h' THEN 14400
                           WHEN '1d' THEN 86400
                           ELSE 60
                       END AS expected_candles
            FROM ohlcv
            WHERE exchange = $1
            GROUP BY symbol, timeframe
            ORDER BY symbol, timeframe
        """, exchange)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame([dict(r) for r in rows])
    df["expected_candles"] = df["expected_candles"].astype(int)
    df["coverage_pct"] = round(df["row_count"] / df["expected_candles"] * 100, 1)
    return df
