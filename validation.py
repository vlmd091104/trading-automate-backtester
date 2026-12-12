from itertools import product
import numpy as np
from engine import BacktestParams, run_backtest
from metrics import compute_metrics


def walk_forward_and_blind_2026(
    arrays: dict[str, np.ndarray],
    base_params: BacktestParams,
    grid: dict[str, list],
    train_bars: int = 50_000,
    test_bars: int = 15_000,
    step_bars: int = 15_000,
    runner=run_backtest,
    param_cls=BacktestParams,
    max_loss_r: float | None = 1.0,
) -> dict:
    if max_loss_r is not None and max_loss_r <= 0:
        raise ValueError("max_loss_r must be positive or None")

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
            p = param_cls(**{**base_params.__dict__, **dict(zip(keys, vals))})
            tr_res = runner(
                arrays, p, start_idx=tr_start, end_idx=tr_end, max_loss_r=None
            )
            m = compute_metrics(tr_res, base_params.initial_capital)
            score = m["net_r"] - 0.001 * m["max_drawdown"] if m["trades"] >= 5 else -1e9
            if score > best_score:
                best_score = score
                best_params = p

        te_res = runner(
            arrays, best_params, start_idx=te_start, end_idx=te_end, max_loss_r=max_loss_r
        )
        te_metrics = compute_metrics(te_res, base_params.initial_capital)
        fold_summaries.append({
            "train_range": (tr_start, tr_end),
            "test_range": (te_start, te_end),
            "best_params": {k: getattr(best_params, k) for k in keys},
            "oos_metrics": te_metrics,
            "stopped_at_loss_limit": te_res["stopped_at_loss_limit"],
        })
        oos_trades.extend(te_res["trades"])
        cursor += step_bars

    blind_params = (
        param_cls(**{**base_params.__dict__, **fold_summaries[-1]["best_params"]})
        if fold_summaries
        else base_params
    )
    blind_res = runner(
        arrays, blind_params, start_idx=blind_start, end_idx=blind_end, max_loss_r=max_loss_r
    )
    blind_metrics = compute_metrics(blind_res, base_params.initial_capital)

    oos_equity = base_params.initial_capital
    oos_peak_equity = oos_equity
    oos_max_drawdown = 0.0
    for trade in oos_trades:
        oos_equity += trade["net_pnl"]
        oos_peak_equity = max(oos_peak_equity, oos_equity)
        oos_max_drawdown = max(oos_max_drawdown, oos_peak_equity - oos_equity)
    oos_metrics = compute_metrics(
        {
            "trades": oos_trades,
            "final_equity": oos_equity,
            "max_drawdown": oos_max_drawdown,
        },
        base_params.initial_capital,
    )

    return {
        "folds": fold_summaries,
        "oos_trades": oos_trades,
        "oos_metrics": oos_metrics,
        "blind_2026_metrics": blind_metrics,
        "blind_2026_trades": blind_res["trades"],
        "blind_2026_stopped_at_loss_limit": blind_res["stopped_at_loss_limit"],
    }