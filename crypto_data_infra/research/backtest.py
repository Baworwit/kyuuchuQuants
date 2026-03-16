"""
research/backtest.py — Vectorized Backtesting Engine (vectorbt)

Strategies:
  1. Trend Following  — EMA crossover + RSI filter + regime filter
  2. Breakout         — Donchian Channel + ATR trailing stop
  3. Mean Reversion   — Bollinger Bands + RSI oversold/overbought (ranging regime)
  4. Multi-Timeframe  — Daily trend direction + 4H entry signals

Key rules:
  - shift(1) all signals → trade on NEXT bar (no look-ahead)
  - Realistic costs: 0.1% taker + 0.05% slippage
  - Regime filter applied per strategy type

Usage:
    result = run_backtest(df, strategy="breakout", dc_period=20)
    sweep  = parameter_sweep(df, strategy="breakout")
"""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import vectorbt as vbt

from research.features import ema, rsi, atr, bollinger_bands
from research.regime import tag_regime

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
DEFAULT_FEE = 0.001        # 0.1% taker fee
DEFAULT_SLIPPAGE = 0.0005  # 0.05% slippage
INIT_CASH = 10_000
SIZE_PCT = 0.95            # use 95% of equity per trade

STRATEGIES = ["trend_following", "breakout", "mean_reversion", "multi_timeframe"]


# ──────────────────────────────────────────────
# Result Container
# ──────────────────────────────────────────────

@dataclass
class BacktestResult:
    """Container for backtest metrics + portfolio object."""
    sharpe: float
    sortino: float
    max_dd: float
    total_return: float
    win_rate: float
    profit_factor: float
    total_trades: int
    calmar: float
    portfolio: object  # vbt.Portfolio

    def passed(self, min_sharpe: float = 1.0, max_dd: float = 0.25,
               min_pf: float = 1.3, min_trades: int = 100) -> bool:
        return (self.sharpe >= min_sharpe
                and abs(self.max_dd) <= max_dd
                and self.profit_factor >= min_pf
                and self.total_trades >= min_trades)

    def summary(self) -> dict:
        return {
            "sharpe": round(self.sharpe, 3),
            "sortino": round(self.sortino, 3),
            "max_dd": f"{self.max_dd:.2%}",
            "total_return": f"{self.total_return:.2%}",
            "win_rate": f"{self.win_rate:.2%}",
            "profit_factor": round(self.profit_factor, 3),
            "total_trades": self.total_trades,
            "calmar": round(self.calmar, 3),
            "passed": self.passed(),
        }

    def __repr__(self):
        status = "PASS" if self.passed() else "FAIL"
        return (f"BacktestResult({status} | Sharpe={self.sharpe:.2f} "
                f"MaxDD={self.max_dd:.1%} PF={self.profit_factor:.2f} "
                f"Trades={self.total_trades})")


def _shift_signals(entries: pd.Series, exits: pd.Series):
    """shift(1) to trade on next bar — no look-ahead bias."""
    entries = entries.shift(1).infer_objects(copy=False).fillna(False).astype(bool)
    exits = exits.shift(1).infer_objects(copy=False).fillna(False).astype(bool)
    return entries, exits


# ──────────────────────────────────────────────
# Strategy 1: Trend Following (EMA crossover)
# ──────────────────────────────────────────────

def trend_following_signals(close: pd.Series,
                            ema_fast: int = 12,
                            ema_slow: int = 26,
                            rsi_window: int = 14,
                            rsi_entry: float = 65,
                            rsi_exit: float = 75,
                            regime_series: pd.Series | None = None,
                            ) -> tuple[pd.Series, pd.Series]:
    """
    Entry: EMA fast > EMA slow AND RSI < rsi_entry AND regime == 'trending'
    Exit:  EMA fast < EMA slow OR RSI > rsi_exit
    """
    fast = ema(close, ema_fast)
    slow = ema(close, ema_slow)
    rsi_val = rsi(close, rsi_window)

    entries = (fast > slow) & (rsi_val < rsi_entry)
    exits = (fast < slow) | (rsi_val > rsi_exit)

    if regime_series is not None:
        entries = entries & (regime_series == "trending")

    return _shift_signals(entries, exits)


# ──────────────────────────────────────────────
# Strategy 2: Breakout (Donchian Channel + ATR stop)
# ──────────────────────────────────────────────

def breakout_signals(high: pd.Series, low: pd.Series, close: pd.Series,
                     dc_period: int = 20,
                     atr_period: int = 14,
                     atr_sl_mult: float = 2.0,
                     regime_series: pd.Series | None = None,
                     ) -> tuple[pd.Series, pd.Series]:
    """
    Entry: Close breaks above Donchian upper band AND regime == 'trending'
    Exit:  Close drops below entry_price - ATR × multiplier (trailing stop)
           OR close breaks below Donchian lower band

    Donchian Channel = highest high / lowest low of last N bars.
    """
    dc_upper = high.rolling(dc_period, min_periods=dc_period).max()
    dc_lower = low.rolling(dc_period, min_periods=dc_period).min()
    atr_val = atr(high, low, close, atr_period)

    # Entry: breakout above upper channel
    entries = close > dc_upper.shift(1)  # compare to PREVIOUS bar's channel

    # Exit: break below lower channel OR ATR trailing stop
    trailing_stop = close.rolling(dc_period, min_periods=1).max() - atr_val * atr_sl_mult
    exits = (close < dc_lower.shift(1)) | (close < trailing_stop)

    if regime_series is not None:
        entries = entries & (regime_series == "trending")

    return _shift_signals(entries, exits)


# ──────────────────────────────────────────────
# Strategy 3: Mean Reversion (Bollinger + RSI)
# ──────────────────────────────────────────────

def mean_reversion_signals(close: pd.Series,
                           bb_window: int = 20,
                           bb_std: float = 2.0,
                           rsi_window: int = 14,
                           rsi_oversold: float = 30,
                           rsi_overbought: float = 70,
                           regime_series: pd.Series | None = None,
                           ) -> tuple[pd.Series, pd.Series]:
    """
    Entry: Close < BB lower AND RSI < oversold AND regime == 'ranging'
    Exit:  Close > BB middle OR RSI > overbought

    Mean reversion works best in ranging/low-vol markets.
    """
    bb = bollinger_bands(close, window=bb_window, num_std=bb_std)
    rsi_val = rsi(close, rsi_window)

    entries = (close < bb["bb_lower"]) & (rsi_val < rsi_oversold)
    exits = (close > bb["bb_middle"]) | (rsi_val > rsi_overbought)

    # Only trade in ranging regime (mean reversion fails in trends)
    if regime_series is not None:
        entries = entries & (regime_series == "ranging")

    return _shift_signals(entries, exits)


# ──────────────────────────────────────────────
# Strategy 4: Multi-Timeframe (1D trend + 4H entry)
# ──────────────────────────────────────────────

def multi_timeframe_signals(close_4h: pd.Series,
                            close_1d: pd.Series,
                            ema_fast_4h: int = 12,
                            ema_slow_4h: int = 26,
                            ema_trend_1d: int = 50,
                            rsi_window: int = 14,
                            rsi_entry: float = 60,
                            rsi_exit: float = 75,
                            ) -> tuple[pd.Series, pd.Series]:
    """
    Daily filter: Close > EMA(50) on 1D → bullish bias (only go long)
    4H entry:     EMA fast > EMA slow AND RSI < rsi_entry
    4H exit:      EMA fast < EMA slow OR RSI > rsi_exit

    The 1D signal is resampled to 4H bars (forward-filled).
    """
    # Daily trend filter
    daily_trend = (close_1d > ema(close_1d, ema_trend_1d)).astype(int)

    # Resample daily signal to 4H — forward-fill to match 4H index
    daily_trend_4h = daily_trend.reindex(close_4h.index, method="ffill")

    # 4H signals
    fast = ema(close_4h, ema_fast_4h)
    slow = ema(close_4h, ema_slow_4h)
    rsi_val = rsi(close_4h, rsi_window)

    entries = (fast > slow) & (rsi_val < rsi_entry) & (daily_trend_4h == 1)
    exits = (fast < slow) | (rsi_val > rsi_exit)

    return _shift_signals(entries, exits)


# ──────────────────────────────────────────────
# Unified Backtest Runner
# ──────────────────────────────────────────────

def run_backtest(df: pd.DataFrame,
                 strategy: str = "trend_following",
                 use_regime: bool = True,
                 fee: float = DEFAULT_FEE,
                 slippage: float = DEFAULT_SLIPPAGE,
                 init_cash: float = INIT_CASH,
                 # Daily data for multi-timeframe
                 df_daily: pd.DataFrame | None = None,
                 **params) -> BacktestResult:
    """
    Run a single backtest for any strategy.

    Args:
        df: OHLCV DataFrame (4H)
        strategy: one of STRATEGIES
        use_regime: apply regime filter
        df_daily: daily OHLCV (required for multi_timeframe)
        **params: strategy-specific parameters
    """
    close = df["close"]

    # Regime tagging
    regime = None
    if use_regime:
        tagged = tag_regime(df, method="combined")
        regime = tagged["regime"]

    # Dispatch to strategy
    if strategy == "trend_following":
        entries, exits = trend_following_signals(
            close,
            ema_fast=params.get("ema_fast", 12),
            ema_slow=params.get("ema_slow", 26),
            rsi_window=params.get("rsi_window", 14),
            rsi_entry=params.get("rsi_entry", 65),
            rsi_exit=params.get("rsi_exit", 75),
            regime_series=regime,
        )

    elif strategy == "breakout":
        entries, exits = breakout_signals(
            df["high"], df["low"], close,
            dc_period=params.get("dc_period", 20),
            atr_period=params.get("atr_period", 14),
            atr_sl_mult=params.get("atr_sl_mult", 2.0),
            regime_series=regime,
        )

    elif strategy == "mean_reversion":
        entries, exits = mean_reversion_signals(
            close,
            bb_window=params.get("bb_window", 20),
            bb_std=params.get("bb_std", 2.0),
            rsi_window=params.get("rsi_window", 14),
            rsi_oversold=params.get("rsi_oversold", 30),
            rsi_overbought=params.get("rsi_overbought", 70),
            regime_series=regime,
        )

    elif strategy == "multi_timeframe":
        if df_daily is None:
            raise ValueError("multi_timeframe requires df_daily parameter")
        entries, exits = multi_timeframe_signals(
            close, df_daily["close"],
            ema_fast_4h=params.get("ema_fast_4h", 12),
            ema_slow_4h=params.get("ema_slow_4h", 26),
            ema_trend_1d=params.get("ema_trend_1d", 50),
            rsi_window=params.get("rsi_window", 14),
            rsi_entry=params.get("rsi_entry", 60),
            rsi_exit=params.get("rsi_exit", 75),
        )

    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose from {STRATEGIES}")

    pf = vbt.Portfolio.from_signals(
        close=close,
        entries=entries,
        exits=exits,
        fees=fee + slippage,
        init_cash=init_cash,
        size=SIZE_PCT,
        size_type="percent",
        accumulate=False,
        freq="4h",
    )

    return _extract_result(pf)


def _extract_result(pf) -> BacktestResult:
    stats = pf.stats()

    total_trades = int(stats.get("Total Trades", 0))
    win_rate = float(stats.get("Win Rate [%]", 0)) / 100
    sharpe = float(stats.get("Sharpe Ratio", 0))
    sortino = float(stats.get("Sortino Ratio", 0))
    max_dd = float(stats.get("Max Drawdown [%]", 0)) / -100
    total_return = float(stats.get("Total Return [%]", 0)) / 100
    profit_factor = float(stats.get("Profit Factor", 0))

    calmar = 0.0
    if max_dd != 0:
        calmar = total_return / abs(max_dd)

    return BacktestResult(
        sharpe=sharpe, sortino=sortino, max_dd=max_dd,
        total_return=total_return, win_rate=win_rate,
        profit_factor=profit_factor, total_trades=total_trades,
        calmar=calmar, portfolio=pf,
    )


# ──────────────────────────────────────────────
# Parameter Sweep (multi-strategy)
# ──────────────────────────────────────────────

# Default parameter grids per strategy
DEFAULT_GRIDS = {
    "trend_following": {
        "ema_fast": [8, 10, 12, 15, 20],
        "ema_slow": [26, 30, 40, 50, 60],
        "rsi_entry": [60, 65, 70, 75, 80],
    },
    "breakout": {
        "dc_period": [10, 15, 20, 30, 40, 55],
        "atr_sl_mult": [1.5, 2.0, 2.5, 3.0],
    },
    "mean_reversion": {
        "bb_window": [15, 20, 30],
        "bb_std": [1.5, 2.0, 2.5],
        "rsi_oversold": [25, 30, 35],
        "rsi_overbought": [65, 70, 75],
    },
    "multi_timeframe": {
        "ema_fast_4h": [8, 12, 15],
        "ema_slow_4h": [26, 30, 40],
        "ema_trend_1d": [30, 50, 100],
        "rsi_entry": [55, 60, 65],
    },
}


def parameter_sweep(df: pd.DataFrame,
                    strategy: str = "breakout",
                    param_grid: dict | None = None,
                    use_regime: bool = True,
                    fee: float = DEFAULT_FEE,
                    slippage: float = DEFAULT_SLIPPAGE,
                    df_daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Grid search over parameters for any strategy.
    Returns DataFrame sorted by Sharpe descending.
    """
    from itertools import product

    if param_grid is None:
        param_grid = DEFAULT_GRIDS.get(strategy, {})

    keys = list(param_grid.keys())
    values = list(param_grid.values())

    results = []
    combos = list(product(*values))
    total = len(combos)

    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))

        # Skip invalid combos
        if ("ema_fast" in params and "ema_slow" in params
                and params["ema_fast"] >= params["ema_slow"]):
            continue
        if ("ema_fast_4h" in params and "ema_slow_4h" in params
                and params["ema_fast_4h"] >= params["ema_slow_4h"]):
            continue

        try:
            r = run_backtest(df, strategy=strategy, use_regime=use_regime,
                             fee=fee, slippage=slippage,
                             df_daily=df_daily, **params)
            results.append({**params, **r.summary()})
        except Exception as e:
            logger.warning(f"Sweep failed {params}: {e}")

        if (i + 1) % 20 == 0:
            logger.info(f"Sweep progress: {i+1}/{total}")

    sweep_df = pd.DataFrame(results)
    if not sweep_df.empty:
        sweep_df = sweep_df.sort_values("sharpe", ascending=False).reset_index(drop=True)

    n_pass = sweep_df["passed"].sum() if "passed" in sweep_df.columns else 0
    logger.info(f"Sweep {strategy}: {len(results)} combos, {n_pass} passed")
    return sweep_df
