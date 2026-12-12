from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import polars as pl

NY_TZ = ZoneInfo("America/New_York")


@dataclass
class First5mNyParams:
    target_r: float = 10.0
    risk_pct: float = 0.02
    fee_rate: float = 0.001
    contract_mult: float = 1.0
    initial_capital: float = 10_000.0


def extract_ny_session_fields(df: pl.DataFrame) -> dict[str, np.ndarray]:
    """Derive America/New_York date/time flags from UTC 5m timestamps."""
    ts_utc_list = df["ts_utc"].to_list()
    n = len(ts_utc_list)

    ny_ymd = np.zeros(n, dtype=np.int32)
    is_opening_5m = np.zeros(n, dtype=bool)
    is_ny_close_1600 = np.zeros(n, dtype=bool)

    for i, dt_utc in enumerate(ts_utc_list):
        if dt_utc is None:
            continue
        dt_ny: datetime = dt_utc.astimezone(NY_TZ)
        ny_ymd[i] = dt_ny.year * 10000 + dt_ny.month * 100 + dt_ny.day

        # Bars are start-timestamped: the 15:55 bar closes at 16:00 NY.
        if dt_ny.hour == 9 and dt_ny.minute == 30:
            is_opening_5m[i] = True
        if dt_ny.hour == 15 and dt_ny.minute == 55:
            is_ny_close_1600[i] = True

    return {
        "open": df["open"].to_numpy().astype(np.float64),
        "high": df["high"].to_numpy().astype(np.float64),
        "low": df["low"].to_numpy().astype(np.float64),
        "close": df["close"].to_numpy().astype(np.float64),
        "ts_ns": df["ts_utc"].dt.epoch("ns").to_numpy(),
        "years": df["ts_utc"].dt.year().to_numpy().astype(np.int32),
        "ny_ymd": ny_ymd,
        "is_opening_5m": is_opening_5m,
        "is_ny_close_1600": is_ny_close_1600,
    }


def run_first_5m_ny(
    data: dict[str, np.ndarray],
    params: First5mNyParams,
    start_idx: int = 0,
    end_idx: int | None = None,
    max_loss_r: float | None = None,
) -> dict:
    if max_loss_r is not None and max_loss_r <= 0:
        raise ValueError("max_loss_r must be positive or None")

    o = data["open"]
    h = data["high"]
    l = data["low"]
    c = data["close"]
    ts_ns = data["ts_ns"]
    ny_ymd = data["ny_ymd"]
    is_open_bar = data["is_opening_5m"]
    is_close_1600 = data["is_ny_close_1600"]

    n = len(c) if end_idx is None else min(end_idx, len(c))
    equity = params.initial_capital
    peak_equity = equity
    max_dd = 0.0
    cumulative_r = 0.0
    halted = False
    trades: list[dict] = []

    tracked_ymd: int | None = None
    traded_today = False
    pending_dir = 0          # +1 long, -1 short on next bar
    pending_stop = np.nan

    pos_dir = 0
    pos_entry = np.nan
    pos_sl = np.nan
    pos_tp = np.nan
    pos_qty = 0.0
    pos_risk_cash = 0.0
    pos_entry_ts = 0

    def close_pos(exit_px: float, exit_ts: int, reason: str) -> None:
        nonlocal equity, peak_equity, max_dd, cumulative_r, halted
        nonlocal pos_dir, pos_entry, pos_sl, pos_tp, pos_qty, pos_risk_cash
        gross_pnl = pos_dir * (exit_px - pos_entry) * pos_qty * params.contract_mult
        fee = (abs(pos_entry) + abs(exit_px)) * pos_qty * params.contract_mult * params.fee_rate
        net_pnl = gross_pnl - fee
        equity += net_pnl
        r_mult = net_pnl / pos_risk_cash if pos_risk_cash > 0 else 0.0
        cumulative_r += r_mult
        if max_loss_r is not None and cumulative_r <= -max_loss_r + 1e-12:
            halted = True

        trades.append({
            "entry_ts": pos_entry_ts,
            "exit_ts": exit_ts,
            "dir": pos_dir,
            "entry": pos_entry,
            "exit": exit_px,
            "qty": pos_qty,
            "net_pnl": net_pnl,
            "fee": fee,
            "r_mult": r_mult,
            "reason": reason,
        })

        if equity > peak_equity:
            peak_equity = equity
        max_dd = max(max_dd, peak_equity - equity)

        pos_dir = 0
        pos_entry = np.nan
        pos_sl = np.nan
        pos_tp = np.nan
        pos_qty = 0.0
        pos_risk_cash = 0.0

    for i in range(start_idx, n):
        if halted:
            break
        ymd = int(ny_ymd[i])
        t = int(ts_ns[i])

        if tracked_ymd != ymd:
            tracked_ymd = ymd
            traded_today = False
            pending_dir = 0
            pending_stop = np.nan

        # 1) Enter on bar immediately after 09:30 NY opening candle
        if pending_dir != 0 and pos_dir == 0:
            entry_px = float(o[i])
            sl_px = float(pending_stop)
            risk_per_unit = (entry_px - sl_px) if pending_dir == 1 else (sl_px - entry_px)

            if risk_per_unit > 0:
                pos_dir = pending_dir
                pos_entry = entry_px
                pos_sl = sl_px
                pos_tp = entry_px + pos_dir * params.target_r * risk_per_unit
                pos_risk_cash = equity * params.risk_pct
                price_risk_per_unit = risk_per_unit * params.contract_mult
                fee_per_unit = (
                    (abs(entry_px) + abs(sl_px))
                    * params.contract_mult
                    * params.fee_rate
                )
                pos_qty = pos_risk_cash / (price_risk_per_unit + fee_per_unit)
                pos_entry_ts = t

            pending_dir = 0
            pending_stop = np.nan

        # 2) Manage open position (conservative SL before TP on same bar)
        if pos_dir != 0:
            if pos_dir == 1:
                if l[i] <= pos_sl:
                    close_pos(pos_sl, t, "SL")
                elif h[i] >= pos_tp:
                    close_pos(pos_tp, t, "TP")
            else:
                if h[i] >= pos_sl:
                    close_pos(pos_sl, t, "SL")
                elif l[i] <= pos_tp:
                    close_pos(pos_tp, t, "TP")

        if halted:
            break

        # 3) Force close at 16:00 NY time
        if pos_dir != 0 and is_close_1600[i]:
            close_pos(float(c[i]), t, "NY_1600_Close")

        # 4) Evaluate 09:30 NY opening 5m candle
        if is_open_bar[i] and not traded_today and pos_dir == 0:
            traded_today = True
            if c[i] > o[i]:
                pending_dir = 1
                pending_stop = float(l[i])
            elif c[i] < o[i]:
                pending_dir = -1
                pending_stop = float(h[i])

    if pos_dir != 0 and n > start_idx:
        close_pos(float(c[n - 1]), int(ts_ns[n - 1]), "END_OF_WINDOW")

    return {
        "trades": trades,
        "final_equity": equity,
        "max_drawdown": max_dd,
        "stopped_at_loss_limit": halted,
        "cumulative_r": cumulative_r,
    }