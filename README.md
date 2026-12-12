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

## Strategy selection

The existing SMC strategy remains the default:

```powershell
python run.py --strategy smc
```

The first 5-minute NY-session candle strategy can be selected with:

```powershell
python run.py --strategy first5m
```

The runner interprets Parquet `ts` values as Unix milliseconds, charges a default
0.1% notional fee per side, and stops each out-of-sample test fold and blind
holdout after cumulative realized losses reach 1R. Training windows are not
cut short by that limit. Override these defaults with
`--fee-rate` and `--max-fold-loss-r`.
