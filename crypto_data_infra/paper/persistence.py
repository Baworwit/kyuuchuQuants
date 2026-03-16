"""
paper/persistence.py — DB operations for paper trading state.
"""
import logging
from datetime import datetime

from db.connection import db_conn

logger = logging.getLogger(__name__)


async def init_schema():
    """Create paper trading tables if they don't exist."""
    import os
    sql_path = os.path.join(os.path.dirname(__file__), "..", "db", "paper_trading.sql")
    with open(sql_path) as f:
        sql = f.read()
    async with db_conn() as conn:
        await conn.execute(sql)
    logger.info("Paper trading schema initialized")


# ── Positions ──

async def open_position(strategy: str, symbol: str, entry_time: datetime,
                        entry_price: float, size_usd: float,
                        size_qty: float) -> int:
    async with db_conn() as conn:
        row = await conn.fetchrow(
            """INSERT INTO paper_positions
               (strategy, symbol, side, entry_time, entry_price, size_usd, size_qty, status)
               VALUES ($1, $2, 'long', $3, $4, $5, $6, 'open')
               RETURNING id""",
            strategy, symbol, entry_time, entry_price, size_usd, size_qty,
        )
    pos_id = row["id"]
    logger.info(f"Opened {strategy} position #{pos_id}: "
                f"{size_qty:.6f} {symbol} @ {entry_price:.2f} (${size_usd:.2f})")
    return pos_id


async def close_position(pos_id: int, exit_time: datetime, exit_price: float,
                         pnl_usd: float, pnl_pct: float,
                         exit_reason: str = "signal"):
    async with db_conn() as conn:
        await conn.execute(
            """UPDATE paper_positions
               SET exit_time=$1, exit_price=$2, pnl_usd=$3, pnl_pct=$4,
                   exit_reason=$5, status='closed'
               WHERE id=$6""",
            exit_time, exit_price, pnl_usd, pnl_pct, exit_reason, pos_id,
        )
    logger.info(f"Closed position #{pos_id}: exit={exit_price:.2f} "
                f"PnL=${pnl_usd:+.2f} ({pnl_pct:+.2%}) reason={exit_reason}")


async def load_open_positions() -> list[dict]:
    async with db_conn() as conn:
        rows = await conn.fetch(
            "SELECT * FROM paper_positions WHERE status = 'open' ORDER BY entry_time")
    return [dict(r) for r in rows]


# ── Trades ──

async def save_trade(position_id: int, time: datetime, strategy: str,
                     symbol: str, side: str, price: float, qty: float,
                     fee_usd: float, slippage_usd: float) -> int:
    async with db_conn() as conn:
        row = await conn.fetchrow(
            """INSERT INTO paper_trades
               (position_id, time, strategy, symbol, side, price, qty, fee_usd, slippage_usd)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
               RETURNING id""",
            position_id, time, strategy, symbol, side, price, qty,
            fee_usd, slippage_usd,
        )
    return row["id"]


# ── Equity Snapshots ──

async def save_equity_snapshot(time: datetime, snapshots: dict[str, dict]):
    """Save equity for each strategy + combined."""
    async with db_conn() as conn:
        for strat, snap in snapshots.items():
            await conn.execute(
                """INSERT INTO paper_equity (time, strategy, equity_usd, cash_usd,
                                            position_value, drawdown_pct)
                   VALUES ($1, $2, $3, $4, $5, $6)
                   ON CONFLICT (time, strategy) DO UPDATE
                   SET equity_usd=$3, cash_usd=$4, position_value=$5, drawdown_pct=$6""",
                time, strat,
                snap["equity"], snap["cash"],
                snap["position_value"], snap["drawdown"],
            )


async def load_latest_equity() -> dict[str, float]:
    """Get most recent equity per strategy."""
    async with db_conn() as conn:
        rows = await conn.fetch(
            """SELECT DISTINCT ON (strategy) strategy, equity_usd
               FROM paper_equity ORDER BY strategy, time DESC""")
    return {r["strategy"]: r["equity_usd"] for r in rows}


# ── Comparison ──

async def save_comparison(time: datetime, strategy: str, metrics: dict):
    async with db_conn() as conn:
        for metric, vals in metrics.items():
            await conn.execute(
                """INSERT INTO paper_vs_backtest
                   (time, strategy, metric, paper_value, backtest_value, deviation_pct)
                   VALUES ($1, $2, $3, $4, $5, $6)
                   ON CONFLICT (time, strategy, metric) DO UPDATE
                   SET paper_value=$4, backtest_value=$5, deviation_pct=$6""",
                time, strategy, metric,
                vals.get("paper"), vals.get("backtest"), vals.get("deviation"),
            )


# ── Summary Queries ──

async def get_trade_summary() -> dict:
    """Get overall paper trading stats."""
    async with db_conn() as conn:
        total = await conn.fetchval(
            "SELECT COUNT(*) FROM paper_positions WHERE status = 'closed'")
        wins = await conn.fetchval(
            "SELECT COUNT(*) FROM paper_positions WHERE status = 'closed' AND pnl_usd > 0")
        total_pnl = await conn.fetchval(
            "SELECT COALESCE(SUM(pnl_usd), 0) FROM paper_positions WHERE status = 'closed'")
        open_count = await conn.fetchval(
            "SELECT COUNT(*) FROM paper_positions WHERE status = 'open'")
    return {
        "closed_trades": total or 0,
        "wins": wins or 0,
        "win_rate": f"{wins/total:.1%}" if total else "N/A",
        "total_pnl": f"${total_pnl:+.2f}",
        "open_positions": open_count or 0,
    }
