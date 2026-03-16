"""
utils/quality.py — Data quality checks for OHLCV and order book data
Returns list of issue dicts; logs to data_quality_log table.
"""
import logging
from datetime import datetime, timezone
from typing import Any

from db.connection import db_conn

logger = logging.getLogger(__name__)

# Price move >50% in one candle is almost certainly an error
PRICE_SPIKE_THRESHOLD = 0.50
# Volume of 0 on a 1m candle is suspicious (not fatal)
ZERO_VOLUME_WARN = True


def check_ohlcv_quality(rows: list[dict], symbol: str,
                         timeframe: str) -> list[dict]:
    """
    Synchronous quality checks on a batch of OHLCV rows.
    Returns list of issue dicts (empty = clean).
    """
    issues = []
    if not rows:
        return issues

    for i, r in enumerate(rows):
        o, h, l, c, v = r["open"], r["high"], r["low"], r["close"], r["volume"]

        # OHLC sanity
        if not (l <= o <= h and l <= c <= h):
            issues.append({
                "type": "outlier",
                "row": i,
                "detail": f"OHLC invalid: O={o} H={h} L={l} C={c}",
            })

        # Price spike check
        if i > 0:
            prev_close = rows[i - 1]["close"]
            if prev_close and abs(c - prev_close) / prev_close > PRICE_SPIKE_THRESHOLD:
                issues.append({
                    "type": "outlier",
                    "row": i,
                    "detail": f"Price spike {prev_close:.2f}→{c:.2f} "
                              f"({(c-prev_close)/prev_close:.1%})",
                })

        # Zero volume
        if ZERO_VOLUME_WARN and v == 0:
            issues.append({
                "type": "gap",
                "row": i,
                "detail": f"Zero volume at {r['time']}",
            })

    # Gap detection (missing candles)
    times = [r["time"] for r in rows]
    tf_seconds = {"1m": 60, "5m": 300, "15m": 900,
                  "1h": 3600, "4h": 14400, "1d": 86400}
    expected_gap = tf_seconds.get(timeframe, 60)
    for i in range(1, len(times)):
        delta = (times[i] - times[i - 1]).total_seconds()
        if delta > expected_gap * 1.5:
            issues.append({
                "type": "gap",
                "row": i,
                "detail": f"Missing candles between {times[i-1]} and {times[i]} "
                          f"({delta/expected_gap:.0f}× expected gap)",
            })

    return issues


async def log_quality_issues(issues: list[dict], table: str,
                              exchange: str, symbol: str | None = None):
    """Persist quality issues to DB for review."""
    if not issues:
        return
    async with db_conn() as conn:
        await conn.executemany(
            """
            INSERT INTO data_quality_log (time, table_name, exchange, symbol,
                                          issue_type, detail)
            VALUES (NOW(), $1, $2, $3, $4, $5)
            """,
            [(table, exchange, symbol, iss["type"], iss["detail"])
             for iss in issues],
        )
    logger.warning(f"⚠️  {len(issues)} quality issues logged for {symbol}")


def check_orderbook_quality(bid: float, ask: float,
                             symbol: str) -> list[str]:
    """Quick sanity check on L1 order book tick."""
    issues = []
    if bid <= 0 or ask <= 0:
        issues.append(f"Non-positive price: bid={bid} ask={ask}")
    if ask < bid:
        issues.append(f"Inverted book: bid={bid} > ask={ask}")
    spread_pct = (ask - bid) / bid if bid > 0 else 0
    if spread_pct > 0.01:  # >1% spread is very unusual for major pairs
        issues.append(f"Wide spread: {spread_pct:.2%} for {symbol}")
    return issues
