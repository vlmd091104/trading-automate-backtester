from itertools import product
import numpy as np
from engine import BacktestParams, run_backtest


def compute_metrics(result: dict, initial_capital: float) -> dict:
    trades = result["trades"]
    n_trades = len(trades)
    if n_trades == 0:
        return {
            "trades": 0,
            "winrate_pct": 0.0,
            "net_r": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": result["max_drawdown"],
            "net_pnl": result["final_equity"] - initial_capital,
        }

    r_vals = np.array([t["r_mult"] for t in trades], dtype=np.float64)
    pnl_vals = np.array([t["net_pnl"] for t in trades], dtype=np.float64)
    wins = pnl_vals[pnl_vals > 0]
    losses = pnl_vals[pnl_vals < 0]

    gross_profit = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 0 else np.inf

    return {
        "trades": n_trades,
        "winrate_pct": float(100.0 * np.mean(pnl_vals > 0)),
        "net_r": float(np.sum(r_vals)),
        "expectancy_r": float(np.mean(r_vals)),
        "profit_factor": float(pf),
        "max_drawdown": float(result["max_drawdown"]),
        "net_pnl": float(result["final_equity"] - initial_capital),
    }


def walk_forward_and_blind_2026(
    arrays: dict[str, np.ndarray],
    base_params: BacktestParams,
    grid: dict[str, list],
    train_bars: int = 50_000,
    test_bars: int = 15_000,
    step_bars: int = 15_000,
) -> dict:
    years = arrays["years"]
    pre_2026_indices = np.flatnonzero(years < 2026)
    blind_2026_indices = np.flatnonzero(years >= 2026)

    pre_end = int(pre_2026_indices[-1]) + 1 if len(pre_2026_indices) > 0 else 0
    blind_start = int(blind_2026_indices[0]) if len(blind_2026_indices) > 0 else pre_end
    blind_end = int(blind_2026_indices[-1]) + 1 if len(blind_2026_indices) > 0 else pre_end

    keys = list(grid.keys())
    combos = list(product(*[grid[k] for k in keys]))

    fold_summaries = []
    oos_trades = []
    cursor = 0

    while cursor + train_bars + test_bars <= pre_end:
        tr_start, tr_end = cursor, cursor + train_bars
        te_start, te_end = tr_end, tr_end + test_bars

        best_score = -np.inf
        best_params = base_params

        for vals in combos:
            p = BacktestParams(**{**base_params.__dict__, **dict(zip(keys, vals))})
            tr_res = run_backtest(arrays, p, start_idx=tr_start, end_idx=tr_end)
            m = compute_metrics(tr_res, base_params.initial_capital)
            score = m["net_r"] - 0.001 * m["max_drawdown"] if m["trades"] >= 5 else -1e9
            if score > best_score:
                best_score = score
                best_params = p

        te_res = run_backtest(arrays, best_params, start_idx=te_start, end_idx=te_end)
        te_metrics = compute_metrics(te_res, base_params.initial_capital)
        fold_summaries.append({
            "train_range": (tr_start, tr_end),
            "test_range": (te_start, te_end),
            "best_params": {k: getattr(best_params, k) for k in keys},
            "oos_metrics": te_metrics,
        })
        oos_trades.extend(te_res["trades"])
        cursor += step_bars

    blind_params = (
        BacktestParams(**{**base_params.__dict__, **fold_summaries[-1]["best_params"]})
        if fold_summaries
        else base_params
    )
    blind_res = run_backtest(arrays, blind_params, start_idx=blind_start, end_idx=blind_end)
    blind_metrics = compute_metrics(blind_res, base_params.initial_capital)

    return {
        "folds": fold_summaries,
        "oos_trades": oos_trades,
        "blind_2026_metrics": blind_metrics,
        "blind_2026_trades": blind_res["trades"],
    }