import argparse
import json
from pathlib import Path

from config import ExperimentConfig
from data_loader import load_5m_data, precompute_pivots_and_fvgs
from report import save_html_report, save_trades_csv
from validation import walk_forward_and_blind_2026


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
    return parser.parse_args()


def print_metrics_block(title: str, m: dict) -> None:
    print(f"  [{title}]")
    print(
        f"    Trades: {m['trades']} | Winrate: {m['winrate_pct']:.2f}% | "
        f"Net R: {m['net_r']:+.2f}R | Expectancy: {m['expectancy_r']:+.3f}R"
    )
    print(
        f"    Profit Factor: {m['profit_factor']:.2f} | "
        f"Max DD: {m['max_drawdown']:.2f} | Net PnL: {m['net_pnl']:+.2f}"
    )


def run_symbol(symbol: str, cfg: ExperimentConfig, out_root: Path) -> dict:
    print(f"\n=== {symbol} ({cfg.timeframe}) ===")
    df = load_5m_data(cfg.data_root, symbol=symbol, timeframe=cfg.timeframe)
    print(f"Loaded {len(df):,} clean UTC bars.")

    arrays = precompute_pivots_and_fvgs(df, piv_len=cfg.base_params.piv_len)
    results = walk_forward_and_blind_2026(
        arrays=arrays,
        base_params=cfg.base_params,
        grid=cfg.param_grid,
        train_bars=cfg.train_bars,
        test_bars=cfg.test_bars,
        step_bars=cfg.step_bars,
    )

    sym_out = out_root / symbol
    sym_out.mkdir(parents=True, exist_ok=True)

    print(f"Completed {len(results['folds'])} walk-forward fold(s).")
    for idx, fold in enumerate(results["folds"], start=1):
        oos = fold["oos_metrics"]
        print(
            f"  Fold {idx:02d} | params={fold['best_params']} | "
            f"OOS Net R={oos['net_r']:+.2f}R | WR={oos['winrate_pct']:.1f}% | "
            f"PF={oos['profit_factor']:.2f} | DD={oos['max_drawdown']:.2f}"
        )

    print_metrics_block(f"Blind {cfg.blind_year} Holdout", results["blind_2026_metrics"])

    save_trades_csv(results["oos_trades"], sym_out / "oos_trades.csv")
    save_trades_csv(results["blind_2026_trades"], sym_out / f"blind_{cfg.blind_year}_trades.csv")
    save_html_report(
        oos_trades=results["oos_trades"],
        blind_trades=results["blind_2026_trades"],
        out_path=sym_out / "report.html",
    )

    summary = {
        "symbol": symbol,
        "timeframe": cfg.timeframe,
        "folds_count": len(results["folds"]),
        "folds": results["folds"],
        f"blind_{cfg.blind_year}_metrics": results["blind_2026_metrics"],
    }
    (sym_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        data_root=args.data_root,
        symbols=args.symbols,
        timeframe=args.timeframe,
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        step_bars=args.step_bars,
    )
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_summaries = {}
    for sym in cfg.symbols:
        all_summaries[sym] = run_symbol(sym, cfg, out_root)

    (out_root / "all_symbols_summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )
    print(f"\nDone. Reports and CSVs saved under: {out_root.resolve()}")


if __name__ == "__main__":
    main()