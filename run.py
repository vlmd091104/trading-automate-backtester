import argparse
import json
from pathlib import Path

from config import ExperimentConfig
from data_loader import load_5m_data, precompute_pivots_and_fvgs
from engine import BacktestParams, run_backtest
from report import save_html_report, save_trades_csv
from validation import walk_forward_and_blind_2026
from strategy.first_5m_candle import (
    First5mNyParams,
    extract_ny_session_fields,
    run_first_5m_ny,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run walk-forward optimization and 2026 blind holdout backtest."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=".",
        help="Root directory containing <SYMBOL>/<TIMEFRAME>/*.parquet folders[cite: 3].",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTCUSDT"],
        help="One or more market symbols to test (e.g. BTCUSDT ETHUSDT).",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default="5m",
        help="Timeframe subfolder name (default: 5m)[cite: 3].",
    )
    parser.add_argument(
        "--strategy",
        choices=["smc", "first5m"],
        default="smc",
        help="Strategy to backtest: smc or first5m.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs",
        help="Directory for trade CSVs, summary JSON, and HTML reports.",
    )
    parser.add_argument(
        "--train-bars",
        type=int,
        default=50_000,
        help="In-sample training window size in bars.",
    )
    parser.add_argument(
        "--test-bars",
        type=int,
        default=15_000,
        help="Out-of-sample validation window size in bars.",
    )
    parser.add_argument(
        "--step-bars",
        type=int,
        default=15_000,
        help="Step size between walk-forward folds in bars.",
    )
    parser.add_argument(
        "--max-fold-loss-r",
        type=float,
        default=1.0,
        help="Stop a fold after cumulative realized losses reach this many R (default: 1).",
    )
    parser.add_argument(
        "--fee-rate",
        type=float,
        default=0.001,
        help="Per-side fee as a decimal fraction of notional (default: 0.001 = 0.1%%).",
    )
    args = parser.parse_args()
    if args.max_fold_loss_r <= 0:
        parser.error("--max-fold-loss-r must be positive")
    if args.fee_rate < 0:
        parser.error("--fee-rate cannot be negative")
    return args


def print_metrics_block(title: str, m: dict) -> None:
    profit_factor = "N/A" if m["profit_factor"] is None else f"{m['profit_factor']:.2f}"
    print(f"  [{title}]")
    print(
        f"    Trades: {m['trades']} | Winrate: {m['winrate_pct']:.2f}% | "
        f"Net R: {m['net_r']:+.2f}R | Expectancy: {m['expectancy_r']:+.3f}R"
    )
    print(
        f"    Profit Factor: {profit_factor} | "
        f"Max DD: {m['max_drawdown']:.2f} | Net PnL: {m['net_pnl']:+.2f}"
    )


def run_symbol(symbol: str, cfg: ExperimentConfig, out_root: Path) -> dict:
    print(f"\n=== {symbol} ({cfg.timeframe}) ===")
    df = load_5m_data(cfg.data_root, symbol=symbol, timeframe=cfg.timeframe)
    print(f"Loaded {len(df):,} clean UTC bars.")

    if cfg.strategy == "first5m":
        arrays = extract_ny_session_fields(df)
        base_params = cfg.first_5m_params
        param_grid = {
            "target_r": [10.0, 8.0, 12.0],
            "risk_pct": [0.02],
            "fee_rate": [cfg.first_5m_params.fee_rate],
            "contract_mult": [cfg.first_5m_params.contract_mult],
        }
        runner = run_first_5m_ny
        param_cls = type(cfg.first_5m_params)
    else:
        arrays = precompute_pivots_and_fvgs(df, piv_len=cfg.base_params.piv_len)
        base_params = cfg.base_params
        param_grid = cfg.param_grid
        runner = run_backtest
        param_cls = type(cfg.base_params)

    results = walk_forward_and_blind_2026(
        arrays=arrays,
        base_params=base_params,
        grid=param_grid,
        train_bars=cfg.train_bars,
        test_bars=cfg.test_bars,
        step_bars=cfg.step_bars,
        runner=runner,
        param_cls=param_cls,
        max_loss_r=cfg.max_fold_loss_r,
    )

    sym_out = out_root / symbol
    sym_out.mkdir(parents=True, exist_ok=True)

    print(f"Completed {len(results['folds'])} walk-forward fold(s).")
    for idx, fold in enumerate(results["folds"], start=1):
        oos = fold["oos_metrics"]
        profit_factor = "N/A" if oos["profit_factor"] is None else f"{oos['profit_factor']:.2f}"
        print(
            f"  Fold {idx:02d} | params={fold['best_params']} | "
            f"OOS Net R={oos['net_r']:+.2f}R | WR={oos['winrate_pct']:.1f}% | "
            f"PF={profit_factor} | DD={oos['max_drawdown']:.2f} | "
            f"Loss limit: {'reached' if fold['stopped_at_loss_limit'] else 'not reached'}"
        )

    print_metrics_block("Pre-blind Holdout Walk-Forward OOS", results["oos_metrics"])
    print_metrics_block(f"Blind {cfg.blind_year} Holdout", results["blind_2026_metrics"])
    print(
        "  Blind holdout loss limit: "
        f"{'reached' if results['blind_2026_stopped_at_loss_limit'] else 'not reached'}"
    )

    save_trades_csv(results["oos_trades"], sym_out / "oos_trades.csv")
    save_trades_csv(results["blind_2026_trades"], sym_out / f"blind_{cfg.blind_year}_trades.csv")
    save_html_report(
        oos_trades=results["oos_trades"],
        blind_trades=results["blind_2026_trades"],
        oos_metrics=results["oos_metrics"],
        blind_metrics=results["blind_2026_metrics"],
        out_path=sym_out / "report.html",
    )

    summary = {
        "symbol": symbol,
        "timeframe": cfg.timeframe,
        "strategy": cfg.strategy,
        "fee_rate": base_params.fee_rate,
        "max_fold_loss_r": cfg.max_fold_loss_r,
        "folds_count": len(results["folds"]),
        "folds": results["folds"],
        "pre_blind_oos_metrics": results["oos_metrics"],
        "blind_holdout_stopped_at_loss_limit": results["blind_2026_stopped_at_loss_limit"],
        f"blind_{cfg.blind_year}_metrics": results["blind_2026_metrics"],
    }
    (sym_out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        data_root=args.data_root,
        symbols=args.symbols,
        timeframe=args.timeframe,
        strategy=args.strategy,
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        step_bars=args.step_bars,
        max_fold_loss_r=args.max_fold_loss_r,
        base_params=BacktestParams(fee_rate=args.fee_rate),
        first_5m_params=First5mNyParams(fee_rate=args.fee_rate),
    )
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for sym in cfg.symbols:
        all_summaries[sym] = run_symbol(sym, cfg, out_root)

    (out_root / "all_symbols_summary.json").write_text(
        json.dumps(all_summaries, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nDone. Reports and CSVs saved under: {out_root.resolve()}")


if __name__ == "__main__":
    main()