"""
paper/signals.py — Live signal generation using existing research modules.

Fetches recent data from TimescaleDB and calls the same signal functions
used in backtesting, ensuring consistency between backtest and paper trading.
"""
import logging
from datetime import datetime, timedelta, timezone

from db.queries import get_ohlcv
from research.backtest import (
    breakout_signals, mean_reversion_signals, multi_timeframe_signals,
)
from research.regime import tag_regime
from paper.config import (
    SYMBOL, TIMEFRAME_4H, TIMEFRAME_1D,
    LOOKBACK_4H, LOOKBACK_1D,
    BREAKOUT_PARAMS, MEAN_REVERSION_PARAMS, MULTI_TF_PARAMS,
)

logger = logging.getLogger(__name__)


async def generate_signals() -> dict[str, tuple[bool, bool]]:
    """
    Fetch recent 4H + 1D data, compute signals for all 3 strategies.

    Returns:
        {"breakout": (entry, exit), "mean_reversion": (entry, exit), "multi_tf": (entry, exit)}
        Each entry/exit is a bool for the latest closed candle.
    """
    now = datetime.now(timezone.utc)

    # Fetch enough history for indicator warmup
    start_4h = now - timedelta(hours=4 * LOOKBACK_4H)
    start_1d = now - timedelta(days=LOOKBACK_1D)

    df_4h = await get_ohlcv(SYMBOL, TIMEFRAME_4H, start=start_4h)
    df_1d = await get_ohlcv(SYMBOL, TIMEFRAME_1D, start=start_1d)

    if len(df_4h) < 100:
        logger.error(f"Insufficient 4H data: {len(df_4h)} bars (need >= 100)")
        return {}
    if len(df_1d) < 50:
        logger.error(f"Insufficient 1D data: {len(df_1d)} bars (need >= 50)")
        return {}

    close = df_4h["close"]
    high = df_4h["high"]
    low = df_4h["low"]

    # Regime detection
    tagged = tag_regime(df_4h, method="combined")
    regime = tagged["regime"]

    results = {}

    # Strategy 1: Breakout
    brk_entries, brk_exits = breakout_signals(
        high, low, close, regime_series=regime, **BREAKOUT_PARAMS)
    results["breakout"] = (bool(brk_entries.iloc[-1]), bool(brk_exits.iloc[-1]))

    # Strategy 2: Mean Reversion
    mr_entries, mr_exits = mean_reversion_signals(
        close, regime_series=regime, **MEAN_REVERSION_PARAMS)
    results["mean_reversion"] = (bool(mr_entries.iloc[-1]), bool(mr_exits.iloc[-1]))

    # Strategy 3: Multi-TF
    mtf_entries, mtf_exits = multi_timeframe_signals(
        close, df_1d["close"], **MULTI_TF_PARAMS)
    results["multi_tf"] = (bool(mtf_entries.iloc[-1]), bool(mtf_exits.iloc[-1]))

    # Log current signals and regime
    current_regime = regime.iloc[-1] if len(regime) > 0 else "unknown"
    current_price = float(close.iloc[-1])
    logger.info(f"Signals @ {current_price:.2f} (regime={current_regime}):")
    for strat, (entry, exit_) in results.items():
        sig = "ENTRY" if entry else ("EXIT" if exit_ else "hold")
        logger.info(f"  {strat:18s}: {sig}")

    return results


async def get_current_price() -> float:
    """Get the latest closed 4H candle price."""
    df = await get_ohlcv(SYMBOL, TIMEFRAME_4H,
                         start=datetime.now(timezone.utc) - timedelta(hours=8))
    if df.empty:
        raise RuntimeError(f"No recent 4H data for {SYMBOL}")
    return float(df["close"].iloc[-1])


async def verify_new_candle(expected_time: datetime) -> bool:
    """Check if the expected 4H candle exists in DB."""
    df = await get_ohlcv(SYMBOL, TIMEFRAME_4H,
                         start=expected_time - timedelta(hours=1),
                         end=expected_time + timedelta(hours=1))
    return not df.empty
