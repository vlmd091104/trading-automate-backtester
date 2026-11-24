import csv
from pathlib import Path
import numpy as np
import plotly.graph_objects as go


def save_trades_csv(trades: list[dict], csv_path: str | Path) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not trades:
        return
    fieldnames = list(trades[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trades)


def save_html_report(
    oos_trades: list[dict],
    blind_trades: list[dict],
    out_path: str | Path = "report.html",
) -> None:
    fig = go.Figure()
    if oos_trades:
        oos_r = np.cumsum([t["r_mult"] for t in oos_trades])
        fig.add_trace(go.Scatter(y=oos_r, mode="lines", name="Stitched OOS Cumulative R (Pre-2026)"))
    if blind_trades:
        b_r = np.cumsum([t["r_mult"] for t in blind_trades])
        fig.add_trace(go.Scatter(y=b_r, mode="lines", name="Blind Holdout Cumulative R (2026)"))

    fig.update_layout(
        title="SMC Backtest: Stitched Walk-Forward OOS vs. Blind 2026 Holdout",
        xaxis_title="Trade #",
        yaxis_title="Cumulative R",
        template="plotly_dark",
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), full_html=True, include_plotlyjs="cdn")