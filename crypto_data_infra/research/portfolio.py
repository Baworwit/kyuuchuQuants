"""
research/portfolio.py — Multi-Strategy Portfolio (Independent Allocation)

Runs Breakout + Mean Reversion + Multi-TF as INDEPENDENT sub-portfolios,
each with its own capital allocation, then combines equity curves.

This avoids signal conflicts (one strategy's exit killing another's position).

Allocation:
  - Multi-TF:       40% (best IS Sharpe, trending regime)
  - Breakout:        35% (robust, trending regime)
  - Mean Reversion:  25% (ranging regime, fewer trades)

Usage:
    result = run_multi_strategy(df_4h, df_1d)
    sweep  = multi_strategy_sweep(df_4h, df_1d)
"""
import logging
from itertools import product

import numpy as np
import pandas as pd
import vectorbt as vbt

from research.backtest import (
    BacktestResult, _shift_signals,
    DEFAULT_FEE, DEFAULT_SLIPPAGE, INIT_CASH,
    breakout_signals, mean_reversion_signals, multi_timeframe_signals,
)
from research.regime import tag_regime

logger = logging.getLogger(__name__)

# Default capital allocation per strategy
DEFAULT_WEIGHTS = {
    "multi_tf": 0.40,
    "breakout": 0.35,
    "mean_reversion": 0.25,
}


# ──────────────────────────────────────────────
# Multi-Strategy Portfolio (independent sub-portfolios)
# ──────────────────────────────────────────────

def run_multi_strategy(
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    weights: dict | None = None,
    fee: float = DEFAULT_FEE,
    slippage: float = DEFAULT_SLIPPAGE,
    init_cash: float = INIT_CASH,
    # Breakout params
    dc_period: int = 40,
    atr_sl_mult: float = 2.5,
    # Mean Reversion params
    bb_window: int = 20,
    bb_std: float = 2.0,
    rsi_oversold: float = 30,
    rsi_overbought: float = 70,
    # Multi-TF params
    ema_fast_4h: int = 8,
    ema_slow_4h: int = 26,
    ema_trend_1d: int = 30,
    rsi_entry: float = 60,
    rsi_exit: float = 75,
) -> BacktestResult:
    """
    Run 3 independent sub-portfolios and combine equity curves.

    Each strategy gets its own capital allocation and manages
    its own entries/exits independently — no signal conflicts.
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    close = df_4h["close"]
    high = df_4h["high"]
    low = df_4h["low"]

    tagged = tag_regime(df_4h, method="combined")
    regime = tagged["regime"]

    cost = fee + slippage
    sub_results = {}

    # ── Sub-portfolio 1: Breakout ──
    brk_entries, brk_exits = breakout_signals(
        high, low, close,
        dc_period=dc_period, atr_sl_mult=atr_sl_mult,
        regime_series=regime,
    )
    pf_brk = vbt.Portfolio.from_signals(
        close=close, entries=brk_entries, exits=brk_exits,
        fees=cost, init_cash=init_cash * weights["breakout"],
        size=0.95, size_type="percent", accumulate=False, freq="4h",
    )
    sub_results["breakout"] = pf_brk

    # ── Sub-portfolio 2: Mean Reversion ──
    mr_entries, mr_exits = mean_reversion_signals(
        close,
        bb_window=bb_window, bb_std=bb_std,
        rsi_oversold=rsi_oversold, rsi_overbought=rsi_overbought,
        regime_series=regime,
    )
    pf_mr = vbt.Portfolio.from_signals(
        close=close, entries=mr_entries, exits=mr_exits,
        fees=cost, init_cash=init_cash * weights["mean_reversion"],
        size=0.95, size_type="percent", accumulate=False, freq="4h",
    )
    sub_results["mean_reversion"] = pf_mr

    # ── Sub-portfolio 3: Multi-TF ──
    mtf_entries, mtf_exits = multi_timeframe_signals(
        close, df_1d["close"],
        ema_fast_4h=ema_fast_4h, ema_slow_4h=ema_slow_4h,
        ema_trend_1d=ema_trend_1d,
        rsi_entry=rsi_entry, rsi_exit=rsi_exit,
    )
    pf_mtf = vbt.Portfolio.from_signals(
        close=close, entries=mtf_entries, exits=mtf_exits,
        fees=cost, init_cash=init_cash * weights["multi_tf"],
        size=0.95, size_type="percent", accumulate=False, freq="4h",
    )
    sub_results["multi_tf"] = pf_mtf

    # ── Combine equity curves ──
    combined_value = sum(pf.value() for pf in sub_results.values())
    combined_returns = combined_value.pct_change().fillna(0)

    # Aggregate trade-level metrics from sub-portfolios
    total_trades = 0
    total_winning = 0
    weighted_pf_sum = 0.0

    for name, pf in sub_results.items():
        stats = pf.stats()
        trades = int(stats.get("Total Trades", 0))
        win_rate = float(stats.get("Win Rate [%]", 0)) / 100
        ret = float(stats.get("Total Return [%]", 0))
        sharpe = float(stats.get("Sharpe Ratio", 0))
        pf_val = float(stats.get("Profit Factor", 0))

        total_trades += trades
        total_winning += int(round(trades * win_rate))
        weighted_pf_sum += pf_val * trades  # weight PF by trade count

        logger.info(f"  {name:18s}: {trades:3d} trades, "
                     f"return={ret:+.1f}%, sharpe={sharpe:.2f}, PF={pf_val:.2f}")

    trade_win_rate = total_winning / total_trades if total_trades > 0 else 0
    trade_pf = weighted_pf_sum / total_trades if total_trades > 0 else 0

    # Build BacktestResult from combined equity
    result = _result_from_returns(combined_returns, combined_value,
                                   init_cash, total_trades,
                                   trade_win_rate, trade_pf)
    return result


def _result_from_returns(returns: pd.Series, value: pd.Series,
                          init_cash: float, total_trades: int,
                          trade_win_rate: float = 0.0,
                          trade_pf: float = 0.0) -> BacktestResult:
    """Build BacktestResult from combined return series with trade-level metrics."""
    clean = returns.replace([np.inf, -np.inf], 0).dropna()
    if len(clean) < 2:
        return BacktestResult(0, 0, 0, 0, 0, 0, 0, 0, None)

    # Sharpe (annualized for 4H = 6 bars/day × 365 days)
    periods_per_year = 6 * 365
    mean_ret = clean.mean()
    std_ret = clean.std()
    sharpe = (mean_ret / std_ret * np.sqrt(periods_per_year)) if std_ret > 0 else 0

    # Sortino
    downside = clean[clean < 0]
    down_std = downside.std() if len(downside) > 0 else std_ret
    sortino = (mean_ret / down_std * np.sqrt(periods_per_year)) if down_std > 0 else 0

    # Total return
    total_return = value.iloc[-1] / init_cash - 1

    # Max drawdown
    cummax = value.cummax()
    dd = (value - cummax) / cummax
    max_dd = dd.min()

    # Use trade-level metrics passed from sub-portfolios
    win_rate = trade_win_rate
    profit_factor = trade_pf

    calmar = total_return / abs(max_dd) if max_dd != 0 else 0

    # Wrap combined returns in a light object for monte_carlo compatibility
    class _MockPortfolio:
        def __init__(self, ret, val):
            self._returns = ret
            self._value = val
        def returns(self):
            return self._returns
        def value(self):
            return self._value
        def stats(self):
            return {
                "Total Trades": total_trades,
                "Sharpe Ratio": sharpe,
                "Sortino Ratio": sortino,
                "Max Drawdown [%]": abs(max_dd) * 100,
                "Total Return [%]": total_return * 100,
                "Win Rate [%]": win_rate * 100,
                "Profit Factor": profit_factor,
            }

    return BacktestResult(
        sharpe=sharpe, sortino=sortino, max_dd=max_dd,
        total_return=total_return, win_rate=win_rate,
        profit_factor=profit_factor, total_trades=total_trades,
        calmar=calmar, portfolio=_MockPortfolio(clean, value),
    )


# ──────────────────────────────────────────────
# Parameter Sweep
# ──────────────────────────────────────────────

DEFAULT_MULTI_GRID = {
    # Breakout
    "dc_period": [20, 30, 40],
    "atr_sl_mult": [2.0, 2.5, 3.0],
    # Mean Reversion
    "bb_window": [15, 20],
    "bb_std": [1.5, 2.0, 2.5],
    "rsi_oversold": [25, 30, 35],
    # Multi-TF
    "ema_fast_4h": [8, 12],
    "ema_slow_4h": [26, 30],
    "ema_trend_1d": [30, 50],
    "rsi_entry": [55, 60],
}


def multi_strategy_sweep(
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    param_grid: dict | None = None,
    fee: float = DEFAULT_FEE,
    slippage: float = DEFAULT_SLIPPAGE,
) -> pd.DataFrame:
    """Grid search over combined strategy parameters."""
    if param_grid is None:
        param_grid = DEFAULT_MULTI_GRID

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(product(*values))
    total = len(combos)

    logger.info(f"Multi-strategy sweep: {total} combinations")

    results = []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo))

        if params.get("ema_fast_4h", 0) >= params.get("ema_slow_4h", 999):
            continue

        try:
            r = run_multi_strategy(df_4h, df_1d, fee=fee,
                                   slippage=slippage, **params)
            results.append({**params, **r.summary()})
        except Exception as e:
            logger.warning(f"Sweep failed {params}: {e}")

        if (i + 1) % 50 == 0:
            logger.info(f"Sweep progress: {i+1}/{total}")

    sweep_df = pd.DataFrame(results)
    if not sweep_df.empty:
        sweep_df = sweep_df.sort_values("sharpe", ascending=False).reset_index(drop=True)

    n_pass = sweep_df["passed"].sum() if "passed" in sweep_df.columns else 0
    logger.info(f"Multi-strategy sweep: {len(results)} combos, {n_pass} passed")
    return sweep_df
