import csv
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def save_trades_csv(trades: list[dict], csv_path: str | Path) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        list(trades[0].keys())
        if trades
        else ["entry_ts", "exit_ts", "dir", "entry", "exit", "qty", "net_pnl", "fee", "r_mult", "reason"]
    )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trades)


def save_html_report(
    oos_trades: list[dict],
    blind_trades: list[dict],
    oos_metrics: dict | None = None,
    blind_metrics: dict | None = None,
    out_path: str | Path = "report.html",
) -> None:
    fig = make_subplots(
        rows=2,
        cols=1,
        specs=[[{"type": "xy"}], [{"type": "table"}]],
        row_heights=[0.72, 0.28],
        vertical_spacing=0.12,
    )
    if oos_trades:
        oos_r = np.cumsum([t["r_mult"] for t in oos_trades])
        fig.add_trace(
            go.Scatter(y=oos_r, mode="lines", name="Pre-blind Walk-Forward OOS Cumulative R"),
            row=1,
            col=1,
        )
    if blind_trades:
        b_r = np.cumsum([t["r_mult"] for t in blind_trades])
        fig.add_trace(
            go.Scatter(y=b_r, mode="lines", name="Blind Holdout Cumulative R (2026)"),
            row=1,
            col=1,
        )

    if oos_metrics is not None and blind_metrics is not None:
        metric_names = [
            ("Trades", "trades"),
            ("Winrate", "winrate_pct"),
            ("Net R", "net_r"),
            ("Expectancy R", "expectancy_r"),
            ("Profit Factor", "profit_factor"),
            ("Max Drawdown", "max_drawdown"),
            ("Net PnL", "net_pnl"),
        ]

        def format_metric(key: str, value: float | None) -> str:
            if value is None:
                return "N/A"
            if key == "winrate_pct":
                return f"{value:.2f}%"
            if key == "expectancy_r":
                return f"{value:.3f}"
            return f"{value:.2f}"

        metric_values = []
        for label, key in metric_names:
            metric_values.append([
                label,
                format_metric(key, oos_metrics[key]),
                format_metric(key, blind_metrics[key]),
            ])
        fig.add_trace(go.Table(
            header={"values": ["Metric", "Pre-blind Walk-Forward OOS", "Blind Holdout (2026)"]},
            cells={"values": list(zip(*metric_values))},
        ), row=2, col=1)

    fig.update_layout(
        title="Backtest: Pre-blind Walk-Forward OOS vs. Blind Holdout",
        xaxis_title="Trade #",
        yaxis_title="Cumulative R",
        template="plotly_dark",
        height=800,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), full_html=True, include_plotlyjs="cdn")