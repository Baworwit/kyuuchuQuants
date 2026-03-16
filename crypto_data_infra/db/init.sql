-- =============================================
-- Quant Crypto Data Infrastructure — DB Schema
-- =============================================

-- OHLCV candles (Hypertable partitioned by time)
CREATE TABLE IF NOT EXISTS ohlcv (
    time        TIMESTAMPTZ     NOT NULL,
    exchange    TEXT            NOT NULL,
    symbol      TEXT            NOT NULL,
    timeframe   TEXT            NOT NULL,   -- '1m','5m','1h','1d'
    open        DOUBLE PRECISION NOT NULL,
    high        DOUBLE PRECISION NOT NULL,
    low         DOUBLE PRECISION NOT NULL,
    close       DOUBLE PRECISION NOT NULL,
    volume      DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (time, exchange, symbol, timeframe)
);
SELECT create_hypertable('ohlcv','time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_ohlcv_sym ON ohlcv (symbol, timeframe, time DESC);

-- Order Book snapshots (L1 — best bid/ask)
CREATE TABLE IF NOT EXISTS orderbook_l1 (
    time        TIMESTAMPTZ     NOT NULL,
    exchange    TEXT            NOT NULL,
    symbol      TEXT            NOT NULL,
    bid_price   DOUBLE PRECISION NOT NULL,
    bid_qty     DOUBLE PRECISION NOT NULL,
    ask_price   DOUBLE PRECISION NOT NULL,
    ask_qty     DOUBLE PRECISION NOT NULL,
    spread      DOUBLE PRECISION GENERATED ALWAYS AS (ask_price - bid_price) STORED
);
SELECT create_hypertable('orderbook_l1','time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_ob_sym ON orderbook_l1 (symbol, time DESC);

-- Individual trades / ticks (collector to be added when needed)
CREATE TABLE IF NOT EXISTS trades (
    time        TIMESTAMPTZ     NOT NULL,
    exchange    TEXT            NOT NULL,
    symbol      TEXT            NOT NULL,
    trade_id    TEXT,
    price       DOUBLE PRECISION NOT NULL,
    amount      DOUBLE PRECISION NOT NULL,
    side        TEXT            NOT NULL,   -- 'buy' or 'sell'
    cost        DOUBLE PRECISION GENERATED ALWAYS AS (price * amount) STORED
);
SELECT create_hypertable('trades','time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_trades_sym ON trades (symbol, time DESC);

-- Data quality log
CREATE TABLE IF NOT EXISTS data_quality_log (
    time        TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    table_name  TEXT            NOT NULL,
    exchange    TEXT            NOT NULL,
    symbol      TEXT,
    issue_type  TEXT            NOT NULL,  -- 'gap','duplicate','stale','outlier'
    detail      TEXT,
    resolved    BOOLEAN         DEFAULT FALSE
);

-- =============================================
-- Continuous Aggregates — pre-computed for research queries
-- =============================================

-- Hourly OHLCV summary from 1m candles (for fast research queries)
CREATE MATERIALIZED VIEW IF NOT EXISTS ohlcv_1h_agg
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', time) AS bucket,
    exchange,
    symbol,
    first(open, time)   AS open,
    max(high)            AS high,
    min(low)             AS low,
    last(close, time)    AS close,
    sum(volume)          AS volume,
    count(*)             AS candle_count
FROM ohlcv
WHERE timeframe = '1m'
GROUP BY bucket, exchange, symbol
WITH NO DATA;

SELECT add_continuous_aggregate_policy('ohlcv_1h_agg',
    start_offset  => INTERVAL '3 days',
    end_offset    => INTERVAL '1 hour',
    schedule_interval => INTERVAL '1 hour',
    if_not_exists => TRUE
);

-- Daily OHLCV summary from 1h candles
CREATE MATERIALIZED VIEW IF NOT EXISTS ohlcv_1d_agg
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 day', time) AS bucket,
    exchange,
    symbol,
    first(open, time)   AS open,
    max(high)            AS high,
    min(low)             AS low,
    last(close, time)    AS close,
    sum(volume)          AS volume,
    count(*)             AS candle_count
FROM ohlcv
WHERE timeframe = '1h'
GROUP BY bucket, exchange, symbol
WITH NO DATA;

SELECT add_continuous_aggregate_policy('ohlcv_1d_agg',
    start_offset  => INTERVAL '7 days',
    end_offset    => INTERVAL '1 day',
    schedule_interval => INTERVAL '1 day',
    if_not_exists => TRUE
);

-- Hourly spread stats from L1 order book (for cost modeling in Phase 2)
CREATE MATERIALIZED VIEW IF NOT EXISTS spread_1h_agg
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', time) AS bucket,
    exchange,
    symbol,
    avg(spread)          AS avg_spread,
    max(spread)          AS max_spread,
    min(spread)          AS min_spread,
    avg(bid_qty + ask_qty) AS avg_depth
FROM orderbook_l1
GROUP BY bucket, exchange, symbol
WITH NO DATA;

SELECT add_continuous_aggregate_policy('spread_1h_agg',
    start_offset  => INTERVAL '3 days',
    end_offset    => INTERVAL '1 hour',
    schedule_interval => INTERVAL '1 hour',
    if_not_exists => TRUE
);

-- =============================================
-- Compression policies
-- =============================================
SELECT add_compression_policy('ohlcv',        INTERVAL '7 days',  if_not_exists => TRUE);
SELECT add_compression_policy('orderbook_l1', INTERVAL '1 day',   if_not_exists => TRUE);
SELECT add_compression_policy('trades',       INTERVAL '3 days',  if_not_exists => TRUE);

-- =============================================
-- Retention policies
-- =============================================
-- OHLCV: keep forever (primary research data)
-- Order book L1: keep 90 days (for spread/impact analysis in Phase 2)
-- Trades: keep 90 days
SELECT add_retention_policy('trades',       INTERVAL '90 days', if_not_exists => TRUE);
SELECT add_retention_policy('orderbook_l1', INTERVAL '90 days', if_not_exists => TRUE);
