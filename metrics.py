import numpy as np


def compute_metrics(result: dict, initial_capital: float) -> dict:
    trades = result["trades"]
    n_trades = len(trades)
    if n_trades == 0:
        return {
            "trades": 0,
            "winrate_pct": 0.0,
            "net_r": 0.0,
            "expectancy_r": 0.0,
            "profit_factor": None,
            "max_drawdown": float(result["max_drawdown"]),
            "net_pnl": float(result["final_equity"] - initial_capital),
        }

    r_vals = np.array([t["r_mult"] for t in trades], dtype=np.float64)
    pnl_vals = np.array([t["net_pnl"] for t in trades], dtype=np.float64)
    wins = pnl_vals[pnl_vals > 0]
    losses = pnl_vals[pnl_vals < 0]

    gross_profit = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(abs(np.sum(losses))) if len(losses) else 0.0
    pf = (gross_profit / gross_loss) if gross_loss > 0 else None

    return {
        "trades": n_trades,
        "winrate_pct": float(100.0 * np.mean(pnl_vals > 0)),
        "net_r": float(np.sum(r_vals)),
        "expectancy_r": float(np.mean(r_vals)),
        "profit_factor": float(pf) if pf is not None else None,
        "max_drawdown": float(result["max_drawdown"]),
        "net_pnl": float(result["final_equity"] - initial_capital),
    }
