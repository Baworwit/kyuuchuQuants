# Phase 1 — Crypto Data Infrastructure

## Structure
```
crypto_data_infra/
├── main.py                  # Entrypoint
├── docker-compose.yml       # TimescaleDB + Redis
├── requirements.txt
├── .env.example             # Copy to .env and fill keys
├── db/
│   ├── init.sql             # Schema (auto-run by Docker)
│   └── connection.py        # Async DB pool
├── collectors/
│   ├── ohlcv.py             # OHLCV backfill + live poll
│   └── orderbook.py         # L1 order book via WebSocket
└── utils/
    └── quality.py           # Data quality checks
```

## Quick Start

### 1. Start DB + Redis
```bash
docker-compose up -d
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure
```bash
cp .env.example .env
# Edit .env — add your Binance API keys (read-only is fine)
```

### 4. Backfill historical data
```bash
python main.py backfill
```

### 5. Start live collection
```bash
python main.py live
```

### 6. Health check
```bash
python main.py health
```

## Data Layers

| Table          | Storage strategy         | Retention  |
|----------------|--------------------------|------------|
| `ohlcv`        | Compress after 7 days    | Forever    |
| `orderbook_l1` | Compress after 1 day     | 30 days    |
| `trades`       | Compress after 3 days    | 90 days    |

## Redis Keys
- `ohlcv:binance:{symbol}:{tf}:last` — Latest close price + timestamp
- `ob:binance:{symbol}:l1` — Latest bid/ask/spread (updated live)

## Next Steps (Phase 2)
- Add trade-tick collector (`collectors/trades.py`)
- Add on-chain data collector (Glassnode API)
- Build feature engineering pipeline on top of `ohlcv` table
- Start backtesting with vectorbt
