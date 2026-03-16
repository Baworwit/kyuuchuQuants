"""
db/connection.py — TimescaleDB connection pool
"""
import os
import logging
from contextlib import asynccontextmanager

import asyncpg
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            host=os.getenv("DB_HOST", "localhost"),
            port=int(os.getenv("DB_PORT", 5432)),
            user=os.getenv("DB_USER", "crypto"),
            password=os.getenv("DB_PASSWORD", "changeme"),
            database=os.getenv("DB_NAME", "cryptodata"),
            min_size=2,
            max_size=10,
            command_timeout=30,
        )
        logger.info("✅ TimescaleDB pool created")
    return _pool


async def close_pool():
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
        logger.info("TimescaleDB pool closed")


@asynccontextmanager
async def db_conn():
    pool = await get_pool()
    async with pool.acquire() as conn:
        yield conn
