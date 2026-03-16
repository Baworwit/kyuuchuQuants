-- =============================================
-- Paper Trading Tables
-- =============================================

-- Active + closed virtual positions
CREATE TABLE IF NOT EXISTS paper_positions (
    id              SERIAL PRIMARY KEY,
    strategy        TEXT            NOT NULL,
    symbol          TEXT            NOT NULL,
    side            TEXT            NOT NULL DEFAULT 'long',
    entry_time      TIMESTAMPTZ     NOT NULL,
    entry_price     DOUBLE PRECISION NOT NULL,
    size_usd        DOUBLE PRECISION NOT NULL,
    size_qty        DOUBLE PRECISION NOT NULL,
    exit_time       TIMESTAMPTZ,
    exit_price      DOUBLE PRECISION,
    pnl_usd         DOUBLE PRECISION,
    pnl_pct         DOUBLE PRECISION,
    exit_reason     TEXT,
    status          TEXT NOT NULL DEFAULT 'open'
);
CREATE INDEX IF NOT EXISTS idx_pp_status ON paper_positions (status, strategy);
CREATE INDEX IF NOT EXISTS idx_pp_time ON paper_positions (entry_time DESC);

-- Every simulated fill
CREATE TABLE IF NOT EXISTS paper_trades (
    id              SERIAL PRIMARY KEY,
    position_id     INTEGER REFERENCES paper_positions(id),
    time            TIMESTAMPTZ     NOT NULL,
    strategy        TEXT            NOT NULL,
    symbol          TEXT            NOT NULL,
    side            TEXT            NOT NULL,
    price           DOUBLE PRECISION NOT NULL,
    qty             DOUBLE PRECISION NOT NULL,
    fee_usd         DOUBLE PRECISION NOT NULL,
    slippage_usd    DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pt_time ON paper_trades (time DESC);

-- Periodic equity snapshots (hypertable for time-series queries)
CREATE TABLE IF NOT EXISTS paper_equity (
    time            TIMESTAMPTZ     NOT NULL,
    strategy        TEXT            NOT NULL,
    equity_usd      DOUBLE PRECISION NOT NULL,
    cash_usd        DOUBLE PRECISION NOT NULL,
    position_value  DOUBLE PRECISION NOT NULL,
    drawdown_pct    DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (time, strategy)
);
SELECT create_hypertable('paper_equity', 'time', if_not_exists => TRUE);

-- Backtest comparison snapshots
CREATE TABLE IF NOT EXISTS paper_vs_backtest (
    time            TIMESTAMPTZ     NOT NULL,
    strategy        TEXT            NOT NULL,
    metric          TEXT            NOT NULL,
    paper_value     DOUBLE PRECISION,
    backtest_value  DOUBLE PRECISION,
    deviation_pct   DOUBLE PRECISION,
    PRIMARY KEY (time, strategy, metric)
);
SELECT create_hypertable('paper_vs_backtest', 'time', if_not_exists => TRUE);
