"""
research/cost_model.py — Transaction Cost & Market Impact Model

4 components: exchange fee + spread + slippage + funding rate
Almgren-Chriss Square Root Model for market impact estimation.

Usage:
    cost = round_trip_cost(fee_bps=10, spread_bps=3, slippage_bps=5, hold_hours=8)
    impact = market_impact(order_usd=50000, adv_usd=1e9, daily_vol=0.03)
    cap = capacity_analysis(sharpe=1.5, avg_daily_pnl=100, symbol="BTC/USDT")
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Slippage Look-Up Table (by asset & order size)
# ──────────────────────────────────────────────
# Tiers: small < $20k, medium < $200k, large >= $200k
# Values in basis points (bps)

SLIPPAGE_TABLE = {
    "BTC/USDT":  {"small": 1,   "medium": 5,   "large": 20},
    "ETH/USDT":  {"small": 2,   "medium": 7,   "large": 30},
    "SOL/USDT":  {"small": 3,   "medium": 15,  "large": 80},
    "BNB/USDT":  {"small": 3,   "medium": 12,  "large": 60},
    "AVAX/USDT": {"small": 5,   "medium": 25,  "large": 150},
    "DEFAULT":   {"small": 10,  "medium": 50,  "large": 500},
}


def get_slippage_bps(symbol: str, order_usd: float) -> float:
    """Get estimated slippage in basis points based on symbol and order size."""
    table = SLIPPAGE_TABLE.get(symbol, SLIPPAGE_TABLE["DEFAULT"])
    if order_usd < 20_000:
        return table["small"]
    elif order_usd < 200_000:
        return table["medium"]
    else:
        return table["large"]


# ──────────────────────────────────────────────
# Round-Trip Cost Calculator
# ──────────────────────────────────────────────

def round_trip_cost(fee_bps: float = 10,
                    spread_bps: float = 3,
                    slippage_bps: float = 5,
                    funding_rate_8h_bps: float = 1,
                    hold_hours: float = 24) -> dict:
    """
    Calculate total round-trip transaction cost.

    All inputs in basis points (1 bps = 0.01%).

    Returns dict with cost breakdown and minimum alpha needed.
    """
    entry_cost = (fee_bps + spread_bps / 2 + slippage_bps) / 10_000
    exit_cost = (fee_bps + spread_bps / 2 + slippage_bps) / 10_000
    funding_cost = (funding_rate_8h_bps / 10_000) * (hold_hours / 8)

    total = entry_cost + exit_cost + funding_cost
    min_alpha = total * 1.5  # need 50% margin above costs

    return {
        "entry_cost": f"{entry_cost:.4%}",
        "exit_cost": f"{exit_cost:.4%}",
        "funding_cost": f"{funding_cost:.4%}",
        "total_round_trip": f"{total:.4%}",
        "total_bps": round(total * 10_000, 1),
        "min_alpha_per_trade": f"{min_alpha:.4%}",
        "min_alpha_bps": round(min_alpha * 10_000, 1),
    }


# ──────────────────────────────────────────────
# Almgren-Chriss Market Impact Model
# ──────────────────────────────────────────────

def market_impact(order_usd: float,
                  adv_usd: float,
                  daily_vol: float,
                  eta: float = 0.1) -> dict:
    """
    Almgren-Chriss Square Root Law: impact = η × σ × √(Q/ADV)

    Args:
        order_usd: Order size in USD
        adv_usd: Average Daily Volume in USD
        daily_vol: Daily volatility (e.g., 0.03 for 3%)
        eta: Market impact coefficient (default 0.1)

    Returns:
        dict with impact estimates
    """
    participation_rate = order_usd / adv_usd
    impact_pct = eta * daily_vol * np.sqrt(participation_rate)

    return {
        "order_usd": f"${order_usd:,.0f}",
        "adv_usd": f"${adv_usd:,.0f}",
        "participation_rate": f"{participation_rate:.4%}",
        "daily_vol": f"{daily_vol:.2%}",
        "impact_pct": f"{impact_pct:.4%}",
        "impact_bps": round(impact_pct * 10_000, 2),
        "impact_usd": f"${order_usd * impact_pct:,.2f}",
    }


# ──────────────────────────────────────────────
# Capacity Analysis
# ──────────────────────────────────────────────

# Approximate ADV in USD for major pairs
DEFAULT_ADV = {
    "BTC/USDT": 15_000_000_000,
    "ETH/USDT": 8_000_000_000,
    "SOL/USDT": 2_000_000_000,
    "BNB/USDT": 1_500_000_000,
    "AVAX/USDT": 300_000_000,
}

DEFAULT_DAILY_VOL = {
    "BTC/USDT": 0.025,
    "ETH/USDT": 0.035,
    "SOL/USDT": 0.050,
    "BNB/USDT": 0.035,
    "AVAX/USDT": 0.055,
}


def capacity_analysis(strategy_alpha_bps: float,
                      trades_per_day: float,
                      symbol: str = "BTC/USDT",
                      fee_bps: float = 10,
                      eta: float = 0.1,
                      max_participation: float = 0.01) -> dict:
    """
    Estimate maximum deployable capital before market impact
    eats all alpha.

    Args:
        strategy_alpha_bps: Expected alpha per trade in bps
        trades_per_day: Average number of trades per day
        symbol: Trading pair
        fee_bps: Exchange fee in bps
        eta: Market impact coefficient
        max_participation: Max participation rate (default 1% of ADV)

    Returns:
        dict with capacity estimates
    """
    adv = DEFAULT_ADV.get(symbol, 500_000_000)
    daily_vol = DEFAULT_DAILY_VOL.get(symbol, 0.04)

    # Max order size from participation constraint
    max_order_participation = adv * max_participation

    # Max order size from alpha constraint
    # alpha = fee + impact → alpha - fee = η × σ × √(Q/ADV)
    # Solve for Q: Q = ADV × ((alpha - fee) / (η × σ))²
    alpha_pct = strategy_alpha_bps / 10_000
    fee_pct = fee_bps / 10_000
    net_alpha = alpha_pct - fee_pct

    if net_alpha <= 0:
        return {
            "symbol": symbol,
            "max_order_usd": "$0",
            "max_capital": "$0",
            "reason": "Alpha does not cover fees",
        }

    q_over_adv = (net_alpha / (eta * daily_vol)) ** 2
    max_order_alpha = adv * q_over_adv

    # Binding constraint
    max_order = min(max_order_participation, max_order_alpha)

    # Total capital = max_order × positions_at_a_time
    # Assume 1 position at a time for simplicity
    max_capital = max_order

    impact = market_impact(max_order, adv, daily_vol, eta)

    return {
        "symbol": symbol,
        "adv_usd": f"${adv:,.0f}",
        "strategy_alpha_bps": strategy_alpha_bps,
        "max_order_usd": f"${max_order:,.0f}",
        "max_capital": f"${max_capital:,.0f}",
        "impact_at_max": impact["impact_bps"],
        "binding_constraint": ("participation"
                               if max_order_participation < max_order_alpha
                               else "alpha_erosion"),
        "trades_per_day": trades_per_day,
        "est_daily_pnl_usd": f"${max_order * net_alpha * trades_per_day:,.0f}",
    }


# ──────────────────────────────────────────────
# Cost-Adjusted Backtest Metrics
# ──────────────────────────────────────────────

def cost_adjusted_analysis(backtest_result,
                           avg_hold_hours: float = 24,
                           symbol: str = "BTC/USDT",
                           order_usd: float = 10_000) -> dict:
    """
    Apply realistic cost model to a BacktestResult and check viability.

    Returns dict with original vs cost-adjusted metrics.
    """
    slippage = get_slippage_bps(symbol, order_usd)
    costs = round_trip_cost(
        fee_bps=10,
        spread_bps=3,
        slippage_bps=slippage,
        funding_rate_8h_bps=1,
        hold_hours=avg_hold_hours,
    )

    summary = backtest_result.summary()
    total_cost_pct = float(costs["total_round_trip"].strip("%")) / 100
    cost_drag = total_cost_pct * backtest_result.total_trades

    return {
        "strategy_sharpe": summary["sharpe"],
        "total_trades": summary["total_trades"],
        "cost_per_trade": costs["total_round_trip"],
        "cost_per_trade_bps": costs["total_bps"],
        "total_cost_drag": f"{cost_drag:.2%}",
        "min_alpha_needed": costs["min_alpha_per_trade"],
        "symbol": symbol,
        "avg_hold_hours": avg_hold_hours,
        "viable": backtest_result.passed(),
    }
