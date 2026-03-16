"""
research/regime.py — Market Regime Detection

Tags each bar with a regime label to avoid misleading backtest results.
Two methods: ADX-based (directional strength) and volatility-based.

Usage:
    df = tag_regime(ohlcv_df)
    # df now has 'regime' column: 'trending' | 'ranging' | 'volatile'
"""
import logging

import numpy as np
import pandas as pd

from research.features import adx, atr

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Regime Types
# ──────────────────────────────────────────────
TRENDING = "trending"
RANGING = "ranging"
VOLATILE = "volatile"


# ──────────────────────────────────────────────
# ADX-Based Regime
# ──────────────────────────────────────────────

def adx_regime(high: pd.Series, low: pd.Series, close: pd.Series,
               window: int = 14,
               trending_threshold: float = 25.0,
               ranging_threshold: float = 20.0) -> pd.Series:
    """
    Classify regime based on ADX value:
      - ADX > trending_threshold  → 'trending'
      - ADX < ranging_threshold   → 'ranging'
      - in between                → 'ranging' (conservative)
    """
    adx_df = adx(high, low, close, window)
    adx_val = adx_df["adx"]

    regime = pd.Series(RANGING, index=close.index)
    regime[adx_val >= trending_threshold] = TRENDING
    regime[adx_val < ranging_threshold] = RANGING
    return regime


# ──────────────────────────────────────────────
# Volatility-Based Regime
# ──────────────────────────────────────────────

def volatility_regime(close: pd.Series,
                      lookback: int = 20,
                      percentile_window: int = 252,
                      high_pct: float = 75,
                      low_pct: float = 25) -> pd.Series:
    """
    Classify regime based on realized volatility percentile:
      - vol > 75th percentile   → 'volatile'
      - vol < 25th percentile   → 'ranging' (low vol = mean-reverting)
      - in between              → 'trending' (moderate vol)
    """
    returns = close.pct_change()
    realized_vol = returns.rolling(lookback, min_periods=lookback).std()

    rolling_high = realized_vol.rolling(
        percentile_window, min_periods=lookback).quantile(high_pct / 100)
    rolling_low = realized_vol.rolling(
        percentile_window, min_periods=lookback).quantile(low_pct / 100)

    regime = pd.Series(TRENDING, index=close.index)
    regime[realized_vol >= rolling_high] = VOLATILE
    regime[realized_vol <= rolling_low] = RANGING
    return regime


# ──────────────────────────────────────────────
# Combined Regime
# ──────────────────────────────────────────────

def combined_regime(high: pd.Series, low: pd.Series, close: pd.Series,
                    adx_window: int = 14,
                    vol_lookback: int = 20,
                    vol_pct_window: int = 252) -> pd.Series:
    """
    Combine ADX + volatility regime for more robust classification.

    Priority logic:
      1. High vol overrides everything → 'volatile'
      2. ADX > 25 and not high vol → 'trending'
      3. Otherwise → 'ranging'
    """
    adx_r = adx_regime(high, low, close, window=adx_window)
    vol_r = volatility_regime(close, lookback=vol_lookback,
                              percentile_window=vol_pct_window)

    regime = pd.Series(RANGING, index=close.index)

    # Layer 1: ADX trending
    regime[adx_r == TRENDING] = TRENDING

    # Layer 2: High vol overrides
    regime[vol_r == VOLATILE] = VOLATILE

    return regime


# ──────────────────────────────────────────────
# Main Interface
# ──────────────────────────────────────────────

def tag_regime(df: pd.DataFrame, method: str = "combined") -> pd.DataFrame:
    """
    Add 'regime' column to OHLCV DataFrame.

    Args:
        df: DataFrame with columns [open, high, low, close, volume]
        method: 'adx', 'volatility', or 'combined' (default)

    Returns:
        DataFrame with added 'regime' column
    """
    result = df.copy()
    h, l, c = df["high"], df["low"], df["close"]

    if method == "adx":
        result["regime"] = adx_regime(h, l, c)
    elif method == "volatility":
        result["regime"] = volatility_regime(c)
    elif method == "combined":
        result["regime"] = combined_regime(h, l, c)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Log regime distribution
    counts = result["regime"].value_counts()
    total = len(result["regime"].dropna())
    for reg, cnt in counts.items():
        logger.info(f"Regime '{reg}': {cnt} bars ({cnt/total:.1%})")

    return result


def regime_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summary statistics per regime for analysis.
    Requires 'regime' and 'close' columns.
    """
    if "regime" not in df.columns:
        raise ValueError("DataFrame must have 'regime' column. Use tag_regime() first.")

    returns = df["close"].pct_change()

    summary = []
    for regime in [TRENDING, RANGING, VOLATILE]:
        mask = df["regime"] == regime
        r = returns[mask]
        if len(r) < 2:
            continue
        summary.append({
            "regime": regime,
            "bars": mask.sum(),
            "pct_of_total": f"{mask.sum() / len(df):.1%}",
            "mean_return": f"{r.mean():.4%}",
            "std_return": f"{r.std():.4%}",
            "sharpe_approx": round(r.mean() / r.std() * np.sqrt(252 * 6), 2)
                if r.std() > 0 else 0,
            "max_drawdown": f"{_max_dd(df['close'][mask]):.2%}",
        })

    return pd.DataFrame(summary)


def _max_dd(prices: pd.Series) -> float:
    """Max drawdown from a price series."""
    if len(prices) < 2:
        return 0.0
    cummax = prices.cummax()
    dd = (prices - cummax) / cummax
    return dd.min()
