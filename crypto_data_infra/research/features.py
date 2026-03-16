"""
research/features.py — Feature Engineering + IC Analysis for Phase 2

Computes technical indicators, normalizes features, and runs
Information Coefficient (IC) analysis for feature selection.

Usage:
    features = compute_features(ohlcv_df)
    ic_report = ic_analysis(features, forward_returns)
"""
import logging

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Technical Indicators
# ──────────────────────────────────────────────

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def adx(high: pd.Series, low: pd.Series, close: pd.Series,
        window: int = 14) -> pd.DataFrame:
    """Compute ADX, +DI, -DI."""
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    plus_dm = ((high - prev_high).clip(lower=0)
               .where(high - prev_high > prev_low - low, 0.0))
    minus_dm = ((prev_low - low).clip(lower=0)
                .where(prev_low - low > high - prev_high, 0.0))

    atr = tr.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / window, min_periods=window,
                                  adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / window, min_periods=window,
                                    adjust=False).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    return pd.DataFrame({
        "adx": adx_val,
        "plus_di": plus_di,
        "minus_di": minus_di,
    }, index=close.index)


def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        window: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()


def bollinger_bands(series: pd.Series, window: int = 20,
                    num_std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: middle, upper, lower, %B, bandwidth."""
    middle = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    pct_b = (series - lower) / (upper - lower).replace(0, np.nan)
    bandwidth = (upper - lower) / middle.replace(0, np.nan)

    return pd.DataFrame({
        "bb_middle": middle,
        "bb_upper": upper,
        "bb_lower": lower,
        "bb_pct_b": pct_b,
        "bb_bandwidth": bandwidth,
    }, index=series.index)


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(close.diff())
    return (volume * direction).cumsum()


def vwap_ratio(high: pd.Series, low: pd.Series, close: pd.Series,
               volume: pd.Series, window: int = 20) -> pd.Series:
    """Rolling VWAP ratio: close / VWAP. > 1 = above VWAP."""
    typical_price = (high + low + close) / 3
    cum_tp_vol = (typical_price * volume).rolling(window, min_periods=window).sum()
    cum_vol = volume.rolling(window, min_periods=window).sum()
    rolling_vwap = cum_tp_vol / cum_vol.replace(0, np.nan)
    return close / rolling_vwap.replace(0, np.nan)


# ──────────────────────────────────────────────
# Feature Computation Pipeline
# ──────────────────────────────────────────────

def compute_features(df: pd.DataFrame,
                     ema_fast: int = 12,
                     ema_slow: int = 26,
                     rsi_window: int = 14,
                     adx_window: int = 14,
                     atr_window: int = 14,
                     bb_window: int = 20,
                     obv_window: int = 20,
                     vwap_window: int = 20) -> pd.DataFrame:
    """
    Compute all features from OHLCV DataFrame.

    Input: DataFrame with columns [open, high, low, close, volume]
    Output: DataFrame with feature columns (NaN rows dropped)
    """
    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]

    features = pd.DataFrame(index=df.index)

    # ── Trend indicators ──
    features["ema_fast"] = ema(c, ema_fast)
    features["ema_slow"] = ema(c, ema_slow)
    features["ema_diff"] = (features["ema_fast"] - features["ema_slow"]) / c
    features["ema_cross"] = np.sign(features["ema_diff"])

    # ── Momentum ──
    features["rsi"] = rsi(c, rsi_window)
    features["rsi_z"] = _rolling_zscore(features["rsi"], window=50)

    # ── Directional ──
    adx_df = adx(h, l, c, adx_window)
    features["adx"] = adx_df["adx"]
    features["plus_di"] = adx_df["plus_di"]
    features["minus_di"] = adx_df["minus_di"]
    features["di_diff"] = (adx_df["plus_di"] - adx_df["minus_di"]) / 100

    # ── Volatility ──
    features["atr"] = atr(h, l, c, atr_window)
    features["atr_pct"] = features["atr"] / c  # ATR as % of price

    bb = bollinger_bands(c, bb_window)
    features["bb_pct_b"] = bb["bb_pct_b"]
    features["bb_bandwidth"] = bb["bb_bandwidth"]

    # ── Volume ──
    features["obv"] = obv(c, v)
    features["obv_slope"] = features["obv"].diff(obv_window) / features["obv"].rolling(
        obv_window, min_periods=obv_window).mean().replace(0, np.nan)
    features["vwap_ratio"] = vwap_ratio(h, l, c, v, vwap_window)
    features["volume_z"] = _rolling_zscore(v, window=50)

    # ── Returns (for context, not as trading signal) ──
    features["ret_1"] = c.pct_change(1)
    features["ret_5"] = c.pct_change(5)
    features["ret_20"] = c.pct_change(20)
    features["realized_vol"] = features["ret_1"].rolling(20, min_periods=20).std() * np.sqrt(252 * 6)  # annualized for 4H

    # Drop warmup NaN rows
    warmup = max(ema_slow, rsi_window, adx_window, atr_window, bb_window, 50)
    features = features.iloc[warmup:]

    logger.info(f"Computed {len(features.columns)} features, "
                f"{len(features)} rows after warmup")
    return features


def compute_forward_returns(close: pd.Series, periods: list[int] | None = None) -> pd.DataFrame:
    """
    Compute forward returns for IC analysis.
    shift(-n) gives the return over the next n bars.
    """
    if periods is None:
        periods = [1, 3, 6, 12]

    fwd = pd.DataFrame(index=close.index)
    for n in periods:
        fwd[f"fwd_ret_{n}"] = close.pct_change(n).shift(-n)
    return fwd


# ──────────────────────────────────────────────
# IC Analysis (Feature Selection)
# ──────────────────────────────────────────────

def ic_analysis(features: pd.DataFrame,
                forward_returns: pd.Series,
                min_ic: float = 0.02,
                max_pvalue: float = 0.05) -> pd.DataFrame:
    """
    Compute Information Coefficient (Spearman rank correlation)
    between each feature and forward returns.

    Returns DataFrame with columns: [feature, ic, ic_abs, pvalue, significant]
    sorted by |IC| descending. Features with IC > min_ic and p < max_pvalue
    are marked significant.
    """
    # Align indices
    common = features.index.intersection(forward_returns.dropna().index)
    feat_aligned = features.loc[common]
    ret_aligned = forward_returns.loc[common]

    results = []
    for col in feat_aligned.columns:
        series = feat_aligned[col].dropna()
        common_idx = series.index.intersection(ret_aligned.dropna().index)
        if len(common_idx) < 30:
            continue

        corr, pval = stats.spearmanr(
            series.loc[common_idx], ret_aligned.loc[common_idx])

        results.append({
            "feature": col,
            "ic": round(corr, 4),
            "ic_abs": round(abs(corr), 4),
            "pvalue": round(pval, 6),
            "significant": abs(corr) > min_ic and pval < max_pvalue,
        })

    report = pd.DataFrame(results).sort_values("ic_abs", ascending=False)
    report = report.reset_index(drop=True)

    n_sig = report["significant"].sum()
    logger.info(f"IC Analysis: {n_sig}/{len(report)} features significant "
                f"(|IC| > {min_ic}, p < {max_pvalue})")
    return report


def select_features(features: pd.DataFrame,
                    ic_report: pd.DataFrame,
                    max_corr: float = 0.7) -> list[str]:
    """
    Select features that are significant AND not redundant.
    Removes highly correlated features (keeps the one with higher IC).
    """
    sig_features = ic_report[ic_report["significant"]]["feature"].tolist()
    if not sig_features:
        logger.warning("No significant features found")
        return []

    # Correlation filter — drop redundant features
    corr_matrix = features[sig_features].corr(method="spearman").abs()
    selected = []
    dropped = set()

    for feat in sig_features:
        if feat in dropped:
            continue
        selected.append(feat)
        # Drop features highly correlated with this one
        correlated = corr_matrix[feat][corr_matrix[feat] > max_corr].index.tolist()
        for other in correlated:
            if other != feat and other not in selected:
                dropped.add(other)

    logger.info(f"Selected {len(selected)} features "
                f"(dropped {len(dropped)} redundant)")
    return selected


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _rolling_zscore(series: pd.Series, window: int = 50) -> pd.Series:
    """Rolling z-score normalization."""
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std()
    return (series - mean) / std.replace(0, np.nan)
