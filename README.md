# trading-automate-backtester
structure of repo:
smc_backtester/
├── pyproject.toml
├── config.py              # Market specs, param grids, WFO & blind holdout settings
├── data_loader.py         # Partitioned Parquet loader (UTC 5m), PDH/PDL, pivots, FVGs
├── engine.py              # Stage 0->1->2->3 state machine, limit fills, SL-first rule, closeEOD
├── validation.py          # Rolling Walk-Forward Optimization + final untouched blind holdout
├── metrics.py             # Winrate, net R, expectancy, max drawdown, profit factor, fold stats
├── report.py              # Interactive local HTML report (Plotly) + CSV/JSON export
└── run.py                 # CLI entrypoint
