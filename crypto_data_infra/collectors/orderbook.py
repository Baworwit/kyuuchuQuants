"""
collectors/orderbook.py — Binance Order Book L1 (best bid/ask)
Uses WebSocket bookTicker stream for low-latency top-of-book snapshots.
Writes to TimescaleDB every N ticks (batch) to avoid write amplification.
"""
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone

import aiohttp
import redis.asyncio as aioredis
from dotenv import load_dotenv

from db.connection import db_conn
from utils.quality import check_orderbook_quality

load_dotenv()
logger = logging.getLogger(__name__)

SYMBOLS = os.getenv("SYMBOLS", "BTC/USDT,ETH/USDT").split(",")
BATCH_SIZE = 50          # rows before flushing to DB
BATCH_INTERVAL = 5.0     # seconds between forced flushes
REDIS_THROTTLE = 0.1     # min seconds between Redis writes per symbol

# Known quote currencies for symbol parsing (ordered by length descending)
QUOTE_CURRENCIES = ["USDT", "BUSD", "USDC", "FDUSD", "TUSD", "BTC", "ETH", "BNB"]


def _ws_stream_name(symbol: str) -> str:
    """Binance WS stream name format: btcusdt@bookTicker"""
    return symbol.replace("/", "").lower() + "@bookTicker"


def _parse_symbol(raw_sym: str) -> str:
    """Parse Binance raw symbol (BTCUSDT) to CCXT format (BTC/USDT).
    Handles multiple quote currencies, not just USDT."""
    for quote in QUOTE_CURRENCIES:
        if raw_sym.endswith(quote):
            base = raw_sym[:-len(quote)]
            return f"{base}/{quote}"
    return raw_sym


async def _flush_buffer(buffer: list[dict]):
    if not buffer:
        return
    async with db_conn() as conn:
        await conn.executemany(
            """
            INSERT INTO orderbook_l1 (time, exchange, symbol,
                                      bid_price, bid_qty, ask_price, ask_qty)
            VALUES ($1,$2,$3,$4,$5,$6,$7)
            """,
            [(r["time"], r["exchange"], r["symbol"],
              r["bid_price"], r["bid_qty"], r["ask_price"], r["ask_qty"])
             for r in buffer],
        )
    logger.debug(f"Flushed {len(buffer)} order book rows")
    buffer.clear()


async def orderbook_stream(redis_client: aioredis.Redis):
    """
    Subscribe to Binance combined WebSocket stream for all symbols.
    Buffers ticks and batch-writes to TimescaleDB.
    """
    streams = "/".join(_ws_stream_name(s) for s in SYMBOLS)
    url = f"wss://stream.binance.com:9443/stream?streams={streams}"

    buffer: list[dict] = []
    last_flush = time.monotonic()
    last_redis_write: dict[str, float] = {}  # per-symbol throttle

    logger.info(f"Connecting to Binance bookTicker WS — {len(SYMBOLS)} symbols")

    while True:  # outer loop handles reconnects
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, heartbeat=30) as ws:
                    logger.info("WebSocket connected")
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            data = json.loads(msg.data).get("data", {})

                            raw_sym = data.get("s", "")
                            symbol = _parse_symbol(raw_sym)

                            bid_price = float(data.get("b", 0))
                            ask_price = float(data.get("a", 0))

                            # Quality check before inserting
                            issues = check_orderbook_quality(
                                bid_price, ask_price, symbol)
                            if issues:
                                logger.warning(
                                    f"OB quality {symbol}: {issues}")
                                continue

                            row = {
                                "time":      datetime.now(timezone.utc),
                                "exchange":  "binance",
                                "symbol":    symbol,
                                "bid_price": bid_price,
                                "bid_qty":   float(data.get("B", 0)),
                                "ask_price": ask_price,
                                "ask_qty":   float(data.get("A", 0)),
                            }
                            buffer.append(row)

                            # Throttled Redis cache — write at most
                            # every REDIS_THROTTLE seconds per symbol
                            now = time.monotonic()
                            last_write = last_redis_write.get(symbol, 0)
                            if now - last_write >= REDIS_THROTTLE:
                                rkey = f"ob:binance:{symbol}:l1"
                                await redis_client.hset(rkey, mapping={
                                    "bid": str(row["bid_price"]),
                                    "ask": str(row["ask_price"]),
                                    "spread": str(round(
                                        row["ask_price"] - row["bid_price"],
                                        8)),
                                    "ts": row["time"].isoformat(),
                                })
                                await redis_client.expire(rkey, 60)
                                last_redis_write[symbol] = now

                            # Flush on size or time threshold
                            elapsed = now - last_flush
                            if len(buffer) >= BATCH_SIZE or elapsed >= BATCH_INTERVAL:
                                await _flush_buffer(buffer)
                                last_flush = time.monotonic()

                        elif msg.type in (aiohttp.WSMsgType.ERROR,
                                          aiohttp.WSMsgType.CLOSED):
                            # Flush remaining buffer before reconnect
                            await _flush_buffer(buffer)
                            logger.warning("WS closed/error, reconnecting...")
                            break

        except Exception as e:
            # Flush buffer on any exception before retry
            try:
                await _flush_buffer(buffer)
            except Exception:
                logger.error(f"Failed to flush buffer on error: {e}")
            logger.error(f"WS error: {e} — retrying in 5s")
            await asyncio.sleep(5)
