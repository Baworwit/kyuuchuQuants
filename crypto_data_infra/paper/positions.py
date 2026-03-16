"""
paper/positions.py — Virtual position management.

Tracks cash and positions per sub-strategy independently.
State machine: FLAT --[entry]--> LONG --[exit]--> FLAT
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime

from paper.config import (
    ALLOCATIONS, INIT_CASH, FEE_PCT, SLIPPAGE_PCT, SIZE_PCT, SYMBOL,
)
from paper import persistence

logger = logging.getLogger(__name__)


@dataclass
class VirtualPosition:
    strategy: str
    symbol: str
    entry_time: datetime
    entry_price: float
    size_usd: float
    size_qty: float
    db_id: int | None = None


class PositionManager:
    """Manages independent sub-portfolios, one position per strategy max."""

    def __init__(self, allocations: dict | None = None, init_cash: float = INIT_CASH):
        self.allocations = allocations or ALLOCATIONS
        self.init_cash = init_cash
        self.cash: dict[str, float] = {
            strat: init_cash * weight
            for strat, weight in self.allocations.items()
        }
        self.positions: dict[str, VirtualPosition | None] = {
            strat: None for strat in self.allocations
        }
        self.peak_equity: dict[str, float] = dict(self.cash)

    async def load_state(self):
        """Recover open positions from DB after restart."""
        open_positions = await persistence.load_open_positions()
        for row in open_positions:
            strat = row["strategy"]
            if strat not in self.positions:
                continue

            pos = VirtualPosition(
                strategy=strat,
                symbol=row["symbol"],
                entry_time=row["entry_time"],
                entry_price=row["entry_price"],
                size_usd=row["size_usd"],
                size_qty=row["size_qty"],
                db_id=row["id"],
            )
            self.positions[strat] = pos

            # Reconstruct cash: initial allocation minus invested amount + fees
            entry_fee = pos.size_usd * FEE_PCT
            self.cash[strat] = (
                self.init_cash * self.allocations[strat] - pos.size_usd - entry_fee
            )
            logger.info(f"Recovered open position: {strat} #{pos.db_id} "
                        f"@ {pos.entry_price:.2f}")

        # Recover peak equity from DB
        latest = await persistence.load_latest_equity()
        for strat, eq in latest.items():
            if strat in self.peak_equity:
                self.peak_equity[strat] = max(self.peak_equity[strat], eq)

        n_open = sum(1 for p in self.positions.values() if p is not None)
        logger.info(f"State loaded: {n_open} open positions, "
                     f"cash={sum(self.cash.values()):.2f}")

    async def process_signals(self, signals: dict[str, tuple[bool, bool]],
                              current_price: float,
                              current_time: datetime) -> list[dict]:
        """
        Process signals for each strategy. Returns list of executed trades.

        For each strategy:
          - FLAT + entry_signal → open long
          - LONG + exit_signal → close long
        """
        trades = []

        for strat, (entry_signal, exit_signal) in signals.items():
            pos = self.positions.get(strat)

            if pos is None and entry_signal:
                # OPEN position
                trade = await self._open(strat, current_price, current_time)
                if trade:
                    trades.append(trade)

            elif pos is not None and exit_signal:
                # CLOSE position
                trade = await self._close(strat, current_price, current_time)
                if trade:
                    trades.append(trade)

        return trades

    async def _open(self, strategy: str, price: float,
                    time: datetime) -> dict | None:
        """Open a new long position for a strategy."""
        cash = self.cash[strategy]
        if cash <= 0:
            logger.warning(f"{strategy}: no cash to open position")
            return None

        # Simulate entry fill with slippage
        fill_price = price * (1 + SLIPPAGE_PCT)
        size_usd = cash * SIZE_PCT
        fee = size_usd * FEE_PCT
        slippage_usd = size_usd * SLIPPAGE_PCT
        size_qty = size_usd / fill_price

        # Deduct from cash
        self.cash[strategy] -= (size_usd + fee)

        # Create position
        pos = VirtualPosition(
            strategy=strategy, symbol=SYMBOL,
            entry_time=time, entry_price=fill_price,
            size_usd=size_usd, size_qty=size_qty,
        )

        # Persist
        pos.db_id = await persistence.open_position(
            strategy, SYMBOL, time, fill_price, size_usd, size_qty)
        await persistence.save_trade(
            pos.db_id, time, strategy, SYMBOL, "buy",
            fill_price, size_qty, fee, slippage_usd)

        self.positions[strategy] = pos
        return {
            "strategy": strategy, "side": "buy", "price": fill_price,
            "qty": size_qty, "fee": fee, "time": time,
        }

    async def _close(self, strategy: str, price: float,
                     time: datetime, reason: str = "signal") -> dict | None:
        """Close an existing long position."""
        pos = self.positions[strategy]
        if pos is None:
            return None

        # Simulate exit fill with slippage
        fill_price = price * (1 - SLIPPAGE_PCT)
        proceeds = pos.size_qty * fill_price
        fee = proceeds * FEE_PCT
        slippage_usd = proceeds * SLIPPAGE_PCT

        # Calculate P&L
        pnl_usd = (proceeds - fee) - pos.size_usd
        pnl_pct = pnl_usd / pos.size_usd

        # Add proceeds to cash
        self.cash[strategy] += (proceeds - fee)

        # Persist
        await persistence.close_position(
            pos.db_id, time, fill_price, pnl_usd, pnl_pct, reason)
        await persistence.save_trade(
            pos.db_id, time, strategy, SYMBOL, "sell",
            fill_price, pos.size_qty, fee, slippage_usd)

        self.positions[strategy] = None
        return {
            "strategy": strategy, "side": "sell", "price": fill_price,
            "qty": pos.size_qty, "fee": fee, "pnl": pnl_usd, "time": time,
        }

    def mark_to_market(self, current_price: float) -> dict[str, dict]:
        """Compute equity snapshot per strategy + combined."""
        snapshots = {}
        total_equity = 0
        total_cash = 0
        total_pos_value = 0

        for strat in self.allocations:
            cash = self.cash[strat]
            pos = self.positions[strat]
            pos_value = pos.size_qty * current_price if pos else 0
            equity = cash + pos_value

            # Track peak for drawdown
            self.peak_equity[strat] = max(self.peak_equity.get(strat, equity), equity)
            dd = (equity - self.peak_equity[strat]) / self.peak_equity[strat] \
                if self.peak_equity[strat] > 0 else 0

            snapshots[strat] = {
                "equity": equity, "cash": cash,
                "position_value": pos_value, "drawdown": dd,
            }
            total_equity += equity
            total_cash += cash
            total_pos_value += pos_value

        # Combined
        peak_combined = sum(self.peak_equity.values())
        dd_combined = (total_equity - peak_combined) / peak_combined \
            if peak_combined > 0 else 0
        snapshots["combined"] = {
            "equity": total_equity, "cash": total_cash,
            "position_value": total_pos_value, "drawdown": dd_combined,
        }

        return snapshots
