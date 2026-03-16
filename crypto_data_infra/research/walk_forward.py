"""
research/walk_forward.py — Walk-Forward Validation + DSR + Monte Carlo

Prevents overfitting by testing strategy on out-of-sample data
using rolling/anchored windows.

Usage:
    wf_results = walk_forward(ohlcv_df, param_grid)
    dsr = deflated_sharpe_ratio(best_sharpe, all_sharpes, n_obs)
    mc  = monte_carlo(returns, n_sims=1000)
"""
import logging
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

from research.backtest import run_backtest, BacktestResult

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Walk-Forward Validation
# ──────────────────────────────────────────────

def walk_forward(df: pd.DataFrame,
                 param_grid: dict | None = None,
                 is_bars: int = 365 * 6,    # 1 year of 4H bars (6 bars/day)
                 oos_bars: int = 90 * 6,     # 3 months of 4H bars
                 step_bars: int = 30 * 6,    # re-optimize every 30 days
                 method: str = "anchored",
                 use_regime: bool = True) -> pd.DataFrame:
    """
    Walk-Forward Validation with in-sample optimization and out-of-sample testing.

    Args:
        df: OHLCV DataFrame
        param_grid: dict of param lists, e.g. {"ema_fast": [8,12], "ema_slow": [26,40]}
        is_bars: In-sample window size (bars)
        oos_bars: Out-of-sample window size (bars)
        step_bars: Step size for rolling forward (bars)
        method: 'anchored' (expanding IS) or 'rolling' (fixed IS)
        use_regime: Pass through to backtest

    Returns:
        DataFrame with per-period IS/OOS results
    """
    if param_grid is None:
        param_grid = {
            "ema_fast": [8, 12, 15],
            "ema_slow": [26, 30, 40],
            "rsi_entry": [60, 65, 70],
        }

    n = len(df)
    min_required = is_bars + oos_bars
    if n < min_required:
        raise ValueError(f"Need at least {min_required} bars, got {n}")

    results = []
    period = 0

    # Starting point for first IS window
    is_start = 0

    while True:
        if method == "anchored":
            is_end = is_bars + period * step_bars
        else:  # rolling
            is_start = period * step_bars
            is_end = is_start + is_bars

        oos_start = is_end
        oos_end = oos_start + oos_bars

        if oos_end > n:
            break

        is_data = df.iloc[is_start:is_end]
        oos_data = df.iloc[oos_start:oos_end]

        # Optimize on IS data
        best_params, is_result = _optimize_params(
            is_data, param_grid, use_regime)

        if best_params is None:
            period += 1
            continue

        # Test on OOS with best IS params
        try:
            oos_result = run_backtest(
                oos_data, use_regime=use_regime, **best_params)
        except Exception as e:
            logger.warning(f"OOS backtest failed period {period}: {e}")
            period += 1
            continue

        is_oos_ratio = (oos_result.sharpe / is_result.sharpe
                        if is_result.sharpe > 0 else 0)

        results.append({
            "period": period,
            "is_start": is_data.index[0],
            "is_end": is_data.index[-1],
            "oos_start": oos_data.index[0],
            "oos_end": oos_data.index[-1],
            "is_bars": len(is_data),
            "oos_bars": len(oos_data),
            "best_params": str(best_params),
            "is_sharpe": round(is_result.sharpe, 3),
            "oos_sharpe": round(oos_result.sharpe, 3),
            "is_oos_ratio": round(is_oos_ratio, 3),
            "oos_return": f"{oos_result.total_return:.2%}",
            "oos_max_dd": f"{oos_result.max_dd:.2%}",
            "oos_trades": oos_result.total_trades,
        })

        logger.info(f"WF period {period}: IS Sharpe={is_result.sharpe:.2f} "
                     f"→ OOS Sharpe={oos_result.sharpe:.2f} "
                     f"(ratio={is_oos_ratio:.2f})")
        period += 1

    wf_df = pd.DataFrame(results)
    if not wf_df.empty:
        avg_ratio = wf_df["is_oos_ratio"].mean()
        logger.info(f"Walk-forward complete: {len(results)} periods, "
                     f"avg IS/OOS ratio={avg_ratio:.2f}")
    return wf_df


def _optimize_params(df: pd.DataFrame, param_grid: dict,
                     use_regime: bool) -> tuple[dict | None, BacktestResult | None]:
    """Find best parameters on in-sample data by Sharpe ratio."""
    keys = list(param_grid.keys())
    values = list(param_grid.values())

    best_sharpe = -np.inf
    best_params = None
    best_result = None

    for combo in product(*values):
        params = dict(zip(keys, combo))
        # Skip invalid combos (fast >= slow)
        if params.get("ema_fast", 0) >= params.get("ema_slow", 999):
            continue

        try:
            result = run_backtest(df, use_regime=use_regime, **params)
            if result.sharpe > best_sharpe:
                best_sharpe = result.sharpe
                best_params = params
                best_result = result
        except Exception:
            continue

    return best_params, best_result


# ──────────────────────────────────────────────
# Deflated Sharpe Ratio (Lopez de Prado 2018)
# ──────────────────────────────────────────────

def deflated_sharpe_ratio(sr_hat: float,
                          sr_all: list[float],
                          n_obs: int,
                          skew: float = 0.0,
                          kurtosis: float = 3.0) -> float:
    """
    Compute Deflated Sharpe Ratio — probability that the best strategy's
    Sharpe is genuine given the number of strategies tried.

    Args:
        sr_hat: Sharpe ratio of the best strategy
        sr_all: Sharpe ratios of ALL strategies tried
        n_obs: Number of observations (bars) in backtest
        skew: Skewness of returns (0 for normal)
        kurtosis: Kurtosis of returns (3 for normal)

    Returns:
        DSR probability (0-1). DSR > 0.5 = likely genuine.
    """
    n_trials = len(sr_all)
    if n_trials <= 1:
        return 1.0

    # Expected max Sharpe under null (all strategies are noise)
    sr_std = np.std(sr_all)
    if sr_std == 0:
        return 1.0

    # Euler-Mascheroni approximation for E[max(SR)] under null
    euler = 0.5772156649
    e_max_sr = sr_std * (
        (1 - euler) * stats.norm.ppf(1 - 1 / n_trials)
        + euler * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    )

    # Variance of Sharpe estimator
    var_sr = (1 + 0.5 * sr_hat ** 2
              - skew * sr_hat
              + ((kurtosis - 3) / 4) * sr_hat ** 2) / n_obs

    if var_sr <= 0:
        return 1.0

    # PSR(SR*) — probability of beating E[max(SR)]
    z = (sr_hat - e_max_sr) / np.sqrt(var_sr)
    dsr = float(stats.norm.cdf(z))

    logger.info(f"DSR: sr_hat={sr_hat:.3f}, E[max_SR]={e_max_sr:.3f}, "
                f"trials={n_trials}, DSR={dsr:.3f}")
    return dsr


# ──────────────────────────────────────────────
# Monte Carlo Simulation
# ──────────────────────────────────────────────

def monte_carlo(returns: pd.Series,
                n_sims: int = 1000,
                seed: int = 42) -> dict:
    """
    Monte Carlo simulation by shuffling trade returns.
    Tests whether the equity curve shape is robust or just lucky sequencing.

    Args:
        returns: Series of per-trade (or per-bar) returns
        n_sims: Number of simulations
        seed: Random seed for reproducibility

    Returns:
        dict with:
          - median_sharpe, p5_sharpe, p95_sharpe
          - median_max_dd, p5_max_dd, p95_max_dd
          - median_total_return, p5_return, p95_return
          - prob_positive: probability of positive total return
    """
    rng = np.random.default_rng(seed)
    clean_returns = returns.dropna().values
    n = len(clean_returns)

    if n < 10:
        logger.warning("Too few returns for Monte Carlo simulation")
        return {}

    sharpes = []
    max_dds = []
    total_returns = []

    for _ in range(n_sims):
        shuffled = rng.permutation(clean_returns)
        equity = np.cumprod(1 + shuffled)

        total_ret = equity[-1] / equity[0] - 1
        total_returns.append(total_ret)

        # Sharpe of shuffled path
        if shuffled.std() > 0:
            sr = shuffled.mean() / shuffled.std() * np.sqrt(252 * 6)
            sharpes.append(sr)

        # Max drawdown
        cummax = np.maximum.accumulate(equity)
        dd = (equity - cummax) / cummax
        max_dds.append(dd.min())

    result = {
        "n_sims": n_sims,
        "n_returns": n,
        "median_sharpe": round(float(np.median(sharpes)), 3),
        "p5_sharpe": round(float(np.percentile(sharpes, 5)), 3),
        "p95_sharpe": round(float(np.percentile(sharpes, 95)), 3),
        "median_max_dd": f"{float(np.median(max_dds)):.2%}",
        "p5_max_dd": f"{float(np.percentile(max_dds, 5)):.2%}",
        "p95_max_dd": f"{float(np.percentile(max_dds, 95)):.2%}",
        "median_total_return": f"{float(np.median(total_returns)):.2%}",
        "p5_return": f"{float(np.percentile(total_returns, 5)):.2%}",
        "p95_return": f"{float(np.percentile(total_returns, 95)):.2%}",
        "prob_positive": f"{(np.array(total_returns) > 0).mean():.1%}",
    }

    logger.info(f"Monte Carlo ({n_sims} sims): median Sharpe={result['median_sharpe']} "
                f"[{result['p5_sharpe']}, {result['p95_sharpe']}]")
    return result
