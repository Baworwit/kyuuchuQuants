"""
collectors/ohlcv.py — Binance OHLCV collector
  • Historical backfill  (fetch years of candles)
  • Live streaming loop  (poll every candle close)
  • Upsert to TimescaleDB, cache last close in Redis
"""
import asyncio
import logging
import os
from datetime import datetime, timezone

import ccxt.async_support as ccxt
import redis.asyncio as aioredis
from dotenv import load_dotenv

from db.connection import db_conn
from utils.quality import check_ohlcv_quality, log_quality_issues

load_dotenv()
logger = logging.getLogger(__name__)

SYMBOLS = os.getenv("SYMBOLS", "BTC/USDT,ETH/USDT").split(",")
TIMEFRAMES = os.getenv("TIMEFRAMES", "1m,5m,1h,4h,1d").split(",")
EXCHANGE_ID = "binance"

# Concurrency limit for backfill to avoid rate limiting
BACKFILL_CONCURRENCY = int(os.getenv("BACKFILL_CONCURRENCY", 3))

# ms per timeframe (for backfill pagination)
TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000,
          "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}

# Poll interval per timeframe (seconds) — no need to poll 4h every minute
TF_POLL_SECONDS = {
    "1m": 55,
    "5m": 4 * 60 + 50,
    "15m": 14 * 60 + 50,
    "1h": 59 * 60 + 50,
    "4h": 4 * 3600 - 10,
    "1d": 24 * 3600 - 10,
}


def _make_exchange() -> ccxt.binance:
    """Create exchange for public data endpoints (no API key needed).
    API keys will be required in Phase 4 (execution engine) for private endpoints.
    """
    return ccxt.binance({
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })


async def _upsert_candles(rows: list[dict]) -> int:
    """Bulk upsert OHLCV rows; returns number inserted."""
    if not rows:
        return 0
    async with db_conn() as conn:
        await conn.executemany(
            """
            INSERT INTO ohlcv (time, exchange, symbol, timeframe,
                               open, high, low, close, volume)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            ON CONFLICT (time, exchange, symbol, timeframe) DO NOTHING
            """,
            [(r["time"], r["exchange"], r["symbol"], r["timeframe"],
              r["open"], r["high"], r["low"], r["close"], r["volume"])
             for r in rows],
        )
    return len(rows)


async def backfill(symbol: str, timeframe: str,
                   since_ms: int | None = None,
                   redis_client: aioredis.Redis | None = None,
                   semaphore: asyncio.Semaphore | None = None):
    """
    Fetch all historical candles from `since_ms` up to now.
    Defaults to a lookback period based on timeframe if since_ms not given.
    Uses semaphore to limit concurrent requests and avoid rate limiting.
    """
    sem = semaphore or asyncio.Semaphore(BACKFILL_CONCURRENCY)

    async with sem:
        exchange = _make_exchange()
        limit = 1000  # Binance max per request

        if since_ms is None:
            tf_days = {"1m": 30, "5m": 90, "15m": 180,
                       "1h": 365, "4h": 730, "1d": 1825}
            days = tf_days.get(timeframe, 365)
            since_ms = int((datetime.now(timezone.utc).timestamp() - days * 86400) * 1000)

        total = 0
        logger.info(f"Backfill {symbol} {timeframe} from "
                    f"{datetime.fromtimestamp(since_ms/1000, tz=timezone.utc).date()}")
        try:
            while True:
                raw = await exchange.fetch_ohlcv(symbol, timeframe,
                                                 since=since_ms, limit=limit)
                if not raw:
                    break

                rows = [{"time": datetime.fromtimestamp(c[0]/1000, tz=timezone.utc),
                         "exchange": EXCHANGE_ID, "symbol": symbol,
                         "timeframe": timeframe,
                         "open": c[1], "high": c[2], "low": c[3],
                         "close": c[4], "volume": c[5]}
                        for c in raw]

                # Quality check + persist issues to DB
                issues = check_ohlcv_quality(rows, symbol, timeframe)
                if issues:
                    logger.warning(f"Quality issues in {symbol}/{timeframe}: "
                                   f"{len(issues)} issue(s)")
                    await log_quality_issues(
                        issues, "ohlcv", EXCHANGE_ID, symbol)

                n = await _upsert_candles(rows)
                total += n

                # Cache latest close in Redis
                if redis_client and rows:
                    key = f"ohlcv:{EXCHANGE_ID}:{symbol}:{timeframe}:last"
                    await redis_client.hset(key, mapping={
                        "close": str(rows[-1]["close"]),
                        "time": rows[-1]["time"].isoformat(),
                    })
                    await redis_client.expire(key, 3600)

                last_ts = raw[-1][0]
                if len(raw) < limit:
                    break
                since_ms = last_ts + TF_MS.get(timeframe, 60_000)
                await asyncio.sleep(0.2)  # respect rate limit

            logger.info(f"Backfill done {symbol} {timeframe}: {total} candles")
        finally:
            await exchange.close()


async def _poll_timeframe(exchange: ccxt.binance, symbol: str, tf: str,
                          last_seen: dict, redis_client: aioredis.Redis):
    """Fetch latest closed candles for one symbol/timeframe pair."""
    try:
        raw = await exchange.fetch_ohlcv(symbol, tf, limit=3)
        if not raw:
            return

        # Last candle may be open — skip it, use second-to-last
        closed = raw[:-1]
        key = (symbol, tf)
        new_rows = [c for c in closed
                    if c[0] > last_seen.get(key, 0)]

        if new_rows:
            rows = [{"time": datetime.fromtimestamp(c[0]/1000, tz=timezone.utc),
                     "exchange": EXCHANGE_ID, "symbol": symbol,
                     "timeframe": tf,
                     "open": c[1], "high": c[2], "low": c[3],
                     "close": c[4], "volume": c[5]}
                    for c in new_rows]
            await _upsert_candles(rows)
            last_seen[key] = new_rows[-1][0]

            # Update Redis cache
            rkey = f"ohlcv:{EXCHANGE_ID}:{symbol}:{tf}:last"
            await redis_client.hset(rkey, mapping={
                "close": str(rows[-1]["close"]),
                "time": rows[-1]["time"].isoformat(),
            })
            logger.debug(f"{symbol} {tf} +{len(rows)} candle(s)")

    except Exception as e:
        logger.error(f"Error fetching {symbol}/{tf}: {e}")


async def _live_tf_loop(exchange: ccxt.binance, tf: str,
                        last_seen: dict, redis_client: aioredis.Redis):
    """Dedicated polling loop for one timeframe, runs at appropriate interval."""
    interval = TF_POLL_SECONDS.get(tf, 55)
    logger.info(f"Live loop for {tf} — polling every {interval}s")

    while True:
        for symbol in SYMBOLS:
            await _poll_timeframe(exchange, symbol, tf, last_seen, redis_client)
            await asyncio.sleep(0.1)  # avoid rate limit burst
        await asyncio.sleep(interval)


async def live_collector(redis_client: aioredis.Redis):
    """
    Poll closed candles per timeframe at appropriate intervals.
    Each timeframe gets its own loop (1m polls every ~55s, 4h every ~4h).
    """
    exchange = _make_exchange()
    logger.info(f"Live collector started — {len(SYMBOLS)} symbols x {len(TIMEFRAMES)} TFs")

    last_seen: dict[tuple, int] = {}

    try:
        loops = [
            _live_tf_loop(exchange, tf, last_seen, redis_client)
            for tf in TIMEFRAMES
        ]
        await asyncio.gather(*loops)
    finally:
        await exchange.close()
