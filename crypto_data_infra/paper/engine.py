"""
paper/engine.py — Main paper trading loop.

Waits for each 4H candle close, generates signals, processes positions,
saves equity snapshots, and periodically compares against backtest.
"""
import asyncio
import logging
from datetime import datetime, timedelta, timezone

from paper.config import (
    CANDLE_BUFFER_SECONDS, CANDLE_RETRY_SECONDS, CANDLE_MAX_RETRIES,
    COMPARISON_INTERVAL,
)
from paper import persistence
from paper.signals import generate_signals, get_current_price, verify_new_candle
from paper.positions import PositionManager
from paper.comparison import run_comparison

logger = logging.getLogger(__name__)

# Binance 4H candle close hours (UTC)
CANDLE_HOURS = [0, 4, 8, 12, 16, 20]


def _next_candle_close(now: datetime) -> datetime:
    """Calculate the next 4H candle close time after `now`."""
    hour = now.hour
    for h in CANDLE_HOURS:
        if h > hour:
            return now.replace(hour=h, minute=0, second=0, microsecond=0)
    # Next day 00:00 UTC
    tomorrow = now.date() + timedelta(days=1)
    return datetime(tomorrow.year, tomorrow.month, tomorrow.day,
                    tzinfo=timezone.utc)


async def run_paper_engine():
    """Main paper trading loop — runs indefinitely."""
    logger.info("=" * 60)
    logger.info("Paper Trading Engine starting")
    logger.info("=" * 60)

    # Initialize DB schema
    await persistence.init_schema()

    # Initialize position manager & recover state
    pm = PositionManager()
    await pm.load_state()

    candle_count = 0

    # Log initial state
    try:
        price = await get_current_price()
        snapshots = pm.mark_to_market(price)
        logger.info(f"Initial equity: ${snapshots['combined']['equity']:.2f}")
    except Exception as e:
        logger.warning(f"Could not get initial price: {e}")

    while True:
        try:
            now = datetime.now(timezone.utc)
            next_close = _next_candle_close(now)
            wait_seconds = (next_close - now).total_seconds() + CANDLE_BUFFER_SECONDS

            logger.info(f"Next 4H candle close: {next_close.strftime('%Y-%m-%d %H:%M')} UTC "
                        f"(waiting {wait_seconds/60:.1f} min)")

            if wait_seconds > 0:
                await asyncio.sleep(wait_seconds)

            # Verify the candle has arrived in DB
            candle_ready = False
            for attempt in range(1, CANDLE_MAX_RETRIES + 1):
                if await verify_new_candle(next_close):
                    candle_ready = True
                    break
                logger.warning(f"Candle not yet in DB, retry {attempt}/{CANDLE_MAX_RETRIES}")
                await asyncio.sleep(CANDLE_RETRY_SECONDS)

            if not candle_ready:
                logger.error("Candle not available after retries — skipping this cycle")
                continue

            # Generate signals
            signals = await generate_signals()
            if not signals:
                logger.warning("No signals generated — skipping cycle")
                continue

            # Get current price
            price = await get_current_price()

            # Process signals → open/close positions
            trades = await pm.process_signals(signals, price, next_close)
            for t in trades:
                pnl_str = f" PnL=${t['pnl']:+.2f}" if "pnl" in t else ""
                logger.info(f"TRADE: {t['strategy']} {t['side']} "
                            f"{t['qty']:.6f} @ {t['price']:.2f}{pnl_str}")

            # Mark to market & save equity snapshot
            snapshots = pm.mark_to_market(price)
            await persistence.save_equity_snapshot(next_close, snapshots)

            combined = snapshots["combined"]
            logger.info(f"Equity: ${combined['equity']:.2f} | "
                        f"Cash: ${combined['cash']:.2f} | "
                        f"Positions: ${combined['position_value']:.2f} | "
                        f"DD: {combined['drawdown']:.2%}")

            # Periodic backtest comparison
            candle_count += 1
            if candle_count % COMPARISON_INTERVAL == 0:
                logger.info("Running backtest comparison...")
                try:
                    await run_comparison(pm)
                except Exception as e:
                    logger.error(f"Comparison failed: {e}")

        except asyncio.CancelledError:
            logger.info("Paper engine shutting down")
            break
        except Exception as e:
            logger.exception(f"Cycle error: {e}")
            # Wait a bit before retrying to avoid tight error loops
            await asyncio.sleep(60)
