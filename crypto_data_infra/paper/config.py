"""
paper/config.py — Paper trading configuration constants.
Must match research/backtest.py and research/portfolio.py defaults exactly.
"""

SYMBOL = "BTC/USDT"
EXCHANGE = "binance"
TIMEFRAME_4H = "4h"
TIMEFRAME_1D = "1d"
INIT_CASH = 10_000.0

ALLOCATIONS = {
    "multi_tf": 0.40,
    "breakout": 0.35,
    "mean_reversion": 0.25,
}

# Cost model — match research/backtest.py
FEE_PCT = 0.001        # 0.1% taker
SLIPPAGE_PCT = 0.0005  # 0.05%
SIZE_PCT = 0.95         # use 95% of strategy cash per trade

# Indicator warmup — bars of history to fetch
LOOKBACK_4H = 300   # ~50 days, enough for EMA50 + ADX14 + BB20
LOOKBACK_1D = 100   # ~100 days for daily EMA30/50

# Strategy parameters — match portfolio.py validated params
BREAKOUT_PARAMS = {"dc_period": 40, "atr_sl_mult": 2.0}
MEAN_REVERSION_PARAMS = {
    "bb_window": 20, "bb_std": 1.5,
    "rsi_oversold": 30, "rsi_overbought": 70,
}
MULTI_TF_PARAMS = {
    "ema_fast_4h": 8, "ema_slow_4h": 26,
    "ema_trend_1d": 30, "rsi_entry": 60, "rsi_exit": 75,
}

# 4H candle close buffer — seconds to wait after expected close
CANDLE_BUFFER_SECONDS = 30
CANDLE_RETRY_SECONDS = 30
CANDLE_MAX_RETRIES = 3

# Comparison — run every N candles (~1 week = 42 × 4H)
COMPARISON_INTERVAL = 42
DEVIATION_WARN_PCT = 30  # warn if paper vs backtest deviates > 30%
