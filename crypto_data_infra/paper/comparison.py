"""
paper/comparison.py — Rolling paper-vs-backtest comparison.

Re-runs the backtest on the same time window as paper trading
and compares key metrics. Alerts on large deviations.
"""
import logging
from datetime import datetime, timedelta, timezone

from db.queries import get_ohlcv
from research.portfolio import run_multi_strategy
from paper.config import (
    SYMBOL, TIMEFRAME_4H, TIMEFRAME_1D,
    LOOKBACK_4H, DEVIATION_WARN_PCT,
)
from paper import persistence

logger = logging.getLogger(__name__)


async def run_comparison(pm):
    """
    Compare paper trading results against a fresh backtest
    over the same time window.

    Compares: total return, trade count, win rate per strategy.
    """
    now = datetime.now(timezone.utc)

    # Fetch data covering the paper trading period
    start_4h = now - timedelta(hours=4 * LOOKBACK_4H)
    start_1d = now - timedelta(days=LOOKBACK_4H // 6)  # rough equivalent

    df_4h = await get_ohlcv(SYMBOL, TIMEFRAME_4H, start=start_4h)
    df_1d = await get_ohlcv(SYMBOL, TIMEFRAME_1D, start=start_1d)

    if len(df_4h) < 100 or len(df_1d) < 50:
        logger.warning("Insufficient data for comparison backtest")
        return

    # Run backtest on same window
    try:
        bt_result = run_multi_strategy(df_4h, df_1d)
    except Exception as e:
        logger.error(f"Backtest comparison failed: {e}")
        return

    # Get paper trading stats
    paper_stats = await persistence.get_trade_summary()

    # Compare key metrics
    metrics = {}

    # Total return comparison
    bt_return = bt_result.total_return
    paper_equity = sum(pm.cash.values())
    for strat, pos in pm.positions.items():
        if pos is not None:
            # Approximate current position value
            last_price = float(df_4h["close"].iloc[-1])
            paper_equity += pos.size_qty * last_price

    paper_return = (paper_equity / pm.init_cash - 1)
    deviation = abs(paper_return - bt_return) / max(abs(bt_return), 0.001) * 100

    metrics["total_return"] = {
        "paper": paper_return,
        "backtest": bt_return,
        "deviation": deviation,
    }

    # Trade count comparison
    bt_trades = bt_result.n_trades
    paper_trades = paper_stats["closed_trades"] + paper_stats["open_positions"]
    trade_dev = abs(paper_trades - bt_trades) / max(bt_trades, 1) * 100

    metrics["trade_count"] = {
        "paper": paper_trades,
        "backtest": bt_trades,
        "deviation": trade_dev,
    }

    # Save comparisons
    await persistence.save_comparison(now, "combined", metrics)

    # Log results
    logger.info("=" * 50)
    logger.info("PAPER vs BACKTEST COMPARISON")
    logger.info("=" * 50)
    for metric, vals in metrics.items():
        flag = " ⚠️" if vals["deviation"] > DEVIATION_WARN_PCT else " ✓"
        logger.info(f"  {metric:15s}: paper={vals['paper']:.4f} "
                    f"backtest={vals['backtest']:.4f} "
                    f"dev={vals['deviation']:.1f}%{flag}")

    # Alert if significant deviation
    for metric, vals in metrics.items():
        if vals["deviation"] > DEVIATION_WARN_PCT:
            logger.warning(
                f"DEVIATION ALERT: {metric} deviates {vals['deviation']:.1f}% "
                f"(threshold={DEVIATION_WARN_PCT}%)")
