from dataclasses import dataclass
import numpy as np


@dataclass
class BacktestParams:
    piv_len: int = 3
    rr_target: float = 2.0
    sl_buffer_pct: float = 0.001   # 0.1% offset on ext
    max_risk_pct_px: float = 0.0   # 0 = disabled; optional cap on |entry - sl| / entry
    risk_pct: float = 0.02         # 2% of account equity per trade
    fee_rate: float = 0.001        # 0.1% of notional value per side
    contract_mult: float = 1.0
    initial_capital: float = 10_000.0
    fib_lo: float = 0.50
    fib_hi: float = 0.618
    close_eod: bool = True


def run_backtest(
    arrays: dict[str, np.ndarray],
    params: BacktestParams,
    start_idx: int = 0,
    end_idx: int | None = None,
    max_loss_r: float | None = None,
) -> dict:
    if max_loss_r is not None and max_loss_r <= 0:
        raise ValueError("max_loss_r must be positive or None")

    high = arrays["high"]
    low = arrays["low"]
    close = arrays["close"]
    pdh = arrays["pdh"]
    pdl = arrays["pdl"]
    session_id = arrays["session_id"]
    ts_ns = arrays["ts_ns"]
    piv_h = arrays["piv_high_price"]
    piv_l = arrays["piv_low_price"]
    fvg_dir = arrays["fvg_dir"]
    fvg_top = arrays["fvg_top"]
    fvg_bot = arrays["fvg_bot"]

    n = len(close) if end_idx is None else min(end_idx, len(close))
    equity = params.initial_capital
    peak_equity = equity
    max_dd = 0.0
    cumulative_r = 0.0
    halted = False
    equity_curve = []
    trades = []

    # Open position state (0 = flat, 1 = long, -1 = short)
    pos_dir = 0
    pos_qty = 0.0
    pos_entry = np.nan
    pos_sl = np.nan
    pos_tp = np.nan
    pos_risk_cash = 0.0
    pos_entry_ts = 0

    # Daily SMC setup state
    stage = 0       # 0: wait sweep, 1: wait MSS, 2: wait FVG limit, 3: done/skip day
    setup_dir = 0   # 1: long, -1: short
    ext_px = np.nan
    leg_end = np.nan
    mss_lvl = np.nan
    order_active = False
    order_entry = np.nan
    order_sl = np.nan
    order_tp = np.nan
    order_risk_cash = 0.0

    # Active FVGs tracked in memory
    f_dirs: list[int] = []
    f_tops: list[float] = []
    f_bots: list[float] = []
    f_bars: list[int] = []
    f_hits: list[bool] = []
    sw_h_px: list[float] = []
    sw_h_bar: list[int] = []
    sw_l_px: list[float] = []
    sw_l_bar: list[int] = []

    def close_position(exit_px: float, exit_ts: int, reason: str) -> None:
        nonlocal equity, peak_equity, max_dd, cumulative_r, halted
        nonlocal pos_dir, pos_qty, pos_entry, pos_sl, pos_tp, pos_risk_cash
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
        dd = peak_equity - equity
        if dd > max_dd:
            max_dd = dd

        pos_dir = 0
        pos_qty = 0.0
        pos_entry = np.nan
        pos_sl = np.nan
        pos_tp = np.nan
        pos_risk_cash = 0.0

    prev_session = session_id[start_idx] if start_idx < n else 0

    for i in range(start_idx, n):
        if halted:
            break
        sid = session_id[i]
        h = high[i]
        l = low[i]
        c = close[i]
        t = ts_ns[i]
        opened_this_bar = False

        # Session rollover at 00:00 UTC
        if sid != prev_session:
            if params.close_eod and pos_dir != 0:
                close_position(float(close[i - 1]), t, "EOD_00UTC")
            stage = 0
            setup_dir = 0
            ext_px = np.nan
            leg_end = np.nan
            mss_lvl = np.nan
            order_active = False
            prev_session = sid
            if halted:
                equity_curve.append((t, equity))
                break

        # 1) Manage active position first (SL evaluated before TP on same bar)
        if pos_dir != 0:
            if pos_dir == 1:
                hit_sl = l <= pos_sl
                hit_tp = h >= pos_tp
                if hit_sl:
                    close_position(pos_sl, t, "SL")
                elif hit_tp:
                    close_position(pos_tp, t, "TP")
            else:
                hit_sl = h >= pos_sl
                hit_tp = l <= pos_tp
                if hit_sl:
                    close_position(pos_sl, t, "SL")
                elif hit_tp:
                    close_position(pos_tp, t, "TP")

        if halted:
            break

        # Record confirmed swings
        if not np.isnan(piv_h[i]):
            sw_h_px.append(float(piv_h[i]))
            sw_h_bar.append(i - params.piv_len)
        if not np.isnan(piv_l[i]):
            sw_l_px.append(float(piv_l[i]))
            sw_l_bar.append(i - params.piv_len)

        # Update FVG mitigation & append new FVG
        for k in range(len(f_dirs)):
            if not f_hits[k]:
                if f_dirs[k] == -1 and h >= f_bots[k]:
                    f_hits[k] = True
                elif f_dirs[k] == 1 and l <= f_tops[k]:
                    f_hits[k] = True

        if fvg_dir[i] != 0:
            f_dirs.append(int(fvg_dir[i]))
            f_tops.append(float(fvg_top[i]))
            f_bots.append(float(fvg_bot[i]))
            f_bars.append(i - 2)
            f_hits.append(False)

        has_levels = not np.isnan(pdh[i]) and not np.isnan(pdl[i])

        # Stage 0: Wait for PDH/PDL sweep
        if stage == 0 and has_levels:
            sweep_h = h > pdh[i]
            sweep_l = l < pdl[i]
            if sweep_h and sweep_l:
                stage = 3
            elif sweep_h:
                setup_dir = -1
                ext_px = float(h)
                leg_end = float(l)
                stage = 1
            elif sweep_l:
                setup_dir = 1
                ext_px = float(l)
                leg_end = float(h)
                stage = 1

        # Stage 1: Wait for MSS inside PDH-PDL range
        elif stage == 1 and has_levels:
            if (setup_dir == -1 and l < pdl[i]) or (setup_dir == 1 and h > pdh[i]):
                stage = 3
            else:
                if setup_dir == -1:
                    if h > ext_px:
                        ext_px = float(h)
                        leg_end = float(l)
                    else:
                        leg_end = min(leg_end, float(l))
                    lvl = np.nan
                    for px, b in zip(reversed(sw_l_px), reversed(sw_l_bar)):
                        if b < i:
                            lvl = px
                            break
                    if not np.isnan(lvl) and (pdl[i] < c < pdh[i]) and c < lvl:
                        mss_lvl = lvl
                        stage = 2
                else:
                    if l < ext_px:
                        ext_px = float(l)
                        leg_end = float(h)
                    else:
                        leg_end = max(leg_end, float(h))
                    lvl = np.nan
                    for px, b in zip(reversed(sw_h_px), reversed(sw_h_bar)):
                        if b < i:
                            lvl = px
                            break
                    if not np.isnan(lvl) and (pdl[i] < c < pdh[i]) and c > lvl:
                        mss_lvl = lvl
                        stage = 2

        # Stage 2: Check pending limit fill, update Fib [0.5, 0.618] FVG zone
        elif stage == 2:
            if order_active and pos_dir == 0:
                filled = (setup_dir == 1 and l <= order_entry) or (setup_dir == -1 and h >= order_entry)
                if filled:
                    pos_dir = setup_dir
                    pos_entry = order_entry
                    pos_sl = order_sl
                    pos_tp = order_tp
                    pos_risk_cash = order_risk_cash
                    pos_entry_ts = t
                    risk_per_unit = abs(pos_entry - pos_sl) * params.contract_mult
                    fee_per_unit = (
                        (abs(pos_entry) + abs(pos_sl))
                        * params.contract_mult
                        * params.fee_rate
                    )
                    total_risk_per_unit = risk_per_unit + fee_per_unit
                    pos_qty = (
                        pos_risk_cash / total_risk_per_unit
                        if total_risk_per_unit > 0
                        else 0.0
                    )
                    order_active = False
                    stage = 3
                    opened_this_bar = True

            if stage == 2:
                if setup_dir == -1:
                    leg_end = min(leg_end, float(l))
                    if h > ext_px:
                        order_active = False
                        stage = 3
                else:
                    leg_end = max(leg_end, float(h))
                    if l < ext_px:
                        order_active = False
                        stage = 3

            if stage == 2:
                z_a = leg_end + params.fib_lo * (ext_px - leg_end)
                z_b = leg_end + params.fib_hi * (ext_px - leg_end)
                z_lo, z_hi = min(z_a, z_b), max(z_a, z_b)

                best_entry = np.nan
                best_dist = np.inf
                for fd, ft, fb, hit in zip(f_dirs, f_tops, f_bots, f_hits):
                    if fd == setup_dir and not hit:
                        edge = fb if setup_dir == -1 else ft
                        right_side = (edge > c) if setup_dir == -1 else (edge < c)
                        if z_lo <= edge <= z_hi and right_side:
                            dist = abs(edge - mss_lvl) if not np.isnan(mss_lvl) else abs(edge - c)
                            if dist < best_dist:
                                best_dist = dist
                                best_entry = edge

                if not np.isnan(best_entry) and pos_dir == 0:
                    sl_px = (
                        ext_px * (1.0 - params.sl_buffer_pct)
                        if setup_dir == 1
                        else ext_px * (1.0 + params.sl_buffer_pct)
                    )
                    risk_dist = abs(best_entry - sl_px)
                    risk_ok = risk_dist > 0 and (
                        params.max_risk_pct_px <= 0 or (risk_dist / best_entry) <= params.max_risk_pct_px
                    )
                    if risk_ok:
                        tp_px = best_entry + setup_dir * params.rr_target * risk_dist
                        order_active = True
                        order_entry = float(best_entry)
                        order_sl = float(sl_px)
                        order_tp = float(tp_px)
                        order_risk_cash = equity * params.risk_pct
                    else:
                        order_active = False
                elif np.isnan(best_entry):
                    order_active = False

        if opened_this_bar and pos_dir != 0:
            if pos_dir == 1:
                if l <= pos_sl:
                    close_position(pos_sl, t, "SL")
                elif h >= pos_tp:
                    close_position(pos_tp, t, "TP")
            else:
                if h >= pos_sl:
                    close_position(pos_sl, t, "SL")
                elif l <= pos_tp:
                    close_position(pos_tp, t, "TP")

        equity_curve.append((t, equity))

    if pos_dir != 0 and n > start_idx:
        close_position(float(close[n - 1]), int(ts_ns[n - 1]), "END_OF_WINDOW")
        equity_curve.append((int(ts_ns[n - 1]), equity))

    return {
        "trades": trades,
        "equity_curve": equity_curve,
        "final_equity": equity,
        "max_drawdown": max_dd,
        "stopped_at_loss_limit": halted,
        "cumulative_r": cumulative_r,
    }