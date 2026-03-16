"""
main.py — CryptoQuants Entrypoint

Usage:
    python main.py backfill          # backfill historical OHLCV
    python main.py live              # start live collectors
    python main.py all               # backfill then live
    python main.py health            # check DB + Redis connectivity
    python main.py paper             # run paper trading engine
"""
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone

import redis.asyncio as aioredis
from dotenv import load_dotenv

from collectors.ohlcv import backfill, live_collector, SYMBOLS, TIMEFRAMES, BACKFILL_CONCURRENCY
from collectors.orderbook import orderbook_stream
from db.connection import close_pool

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)-7s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def _make_redis() -> aioredis.Redis:
    return aioredis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        password=os.getenv("REDIS_PASSWORD", None),
        decode_responses=True,
    )


async def run_backfill():
    redis_client = _make_redis()
    semaphore = asyncio.Semaphore(BACKFILL_CONCURRENCY)
    logger.info(f"Starting backfill — {len(SYMBOLS)} symbols x "
                f"{len(TIMEFRAMES)} timeframes (concurrency={BACKFILL_CONCURRENCY})")
    tasks = []
    for symbol in SYMBOLS:
        for tf in TIMEFRAMES:
            tasks.append(backfill(symbol, tf, redis_client=redis_client,
                                  semaphore=semaphore))
    await asyncio.gather(*tasks)
    await redis_client.aclose()
    logger.info("All backfills complete")


async def run_live():
    redis_client = _make_redis()
    logger.info("Starting live data collection")
    await asyncio.gather(
        live_collector(redis_client),
        orderbook_stream(redis_client),
    )


async def run_paper():
    from paper.engine import run_paper_engine
    await run_paper_engine()


async def run_all():
    await run_backfill()
    await run_live()


async def health_check():
    """Quick check that DB + Redis are reachable."""
    from db.connection import get_pool
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow("SELECT NOW() as t, COUNT(*) as n FROM ohlcv")
            logger.info(f"DB OK — {row['n']} OHLCV rows, server time {row['t']}")
    except Exception as e:
        logger.error(f"DB unreachable: {e}")

    try:
        r = _make_redis()
        pong = await r.ping()
        logger.info(f"Redis OK — {pong}")
        await r.aclose()
    except Exception as e:
        logger.error(f"Redis unreachable: {e}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "live"

    try:
        if mode == "backfill":
            asyncio.run(run_backfill())
        elif mode == "live":
            asyncio.run(run_live())
        elif mode == "all":
            asyncio.run(run_all())
        elif mode == "paper":
            asyncio.run(run_paper())
        elif mode == "health":
            asyncio.run(health_check())
        else:
            print(f"Unknown mode: {mode}")
            print("Usage: python main.py [backfill|live|all|health|paper]")
            sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Shutdown requested")
    finally:
        try:
            asyncio.run(close_pool())
        except Exception:
            pass  # Windows asyncio cleanup — safe to ignore
