from pathlib import Path
import numpy as np
import polars as pl


def load_5m_data(data_root: str | Path, symbol: str, timeframe: str = "5m") -> pl.DataFrame:
    pattern = str(Path(data_root) / symbol / timeframe / "*.parquet")
    df = (
        pl.scan_parquet(pattern)
        .with_columns(
            pl.col("ts")
            .cast(pl.Datetime("us", "UTC"), strict=False)
            .alias("ts_utc")
        )
        .filter(pl.col("ts_utc").is_not_null())
        .sort("ts_utc")
        .unique(subset=["ts_utc"], keep="last")
    ).collect()

    df = df.with_columns(
        pl.col("ts_utc").dt.date().alias("session_date"),
        (pl.col("ts_utc").dt.date() != pl.col("ts_utc").dt.date().shift(1).fill_null(pl.col("ts_utc").dt.date()))
        .cast(pl.Int32)
        .cum_sum()
        .alias("session_id"),
    )

    daily = (
        df.group_by("session_date")
        .agg(
            pl.col("high").max().alias("day_high"),
            pl.col("low").min().alias("day_low"),
        )
        .sort("session_date")
        .with_columns(
            pl.col("day_high").shift(1).alias("pdh"),
            pl.col("day_low").shift(1).alias("pdl"),
        )
        .select("session_date", "pdh", "pdl")
    )

    return df.join(daily, on="session_date", how="left").sort("ts_utc")


def precompute_pivots_and_fvgs(df: pl.DataFrame, piv_len: int) -> dict[str, np.ndarray]:
    highs = df["high"].to_numpy().astype(np.float64)
    lows = df["low"].to_numpy().astype(np.float64)
    closes = df["close"].to_numpy().astype(np.float64)
    pdh = df["pdh"].to_numpy().astype(np.float64)
    pdl = df["pdl"].to_numpy().astype(np.float64)
    session_id = df["session_id"].to_numpy().astype(np.int64)
    ts_ns = df["ts_utc"].dt.epoch("ns").to_numpy()
    years = df["ts_utc"].dt.year().to_numpy().astype(np.int32)

    n = len(highs)
    piv_high_price = np.full(n, np.nan, dtype=np.float64)
    piv_low_price = np.full(n, np.nan, dtype=np.float64)

    # Confirmed at index i when pivot occurred at idx = i - piv_len
    for i in range(2 * piv_len, n):
        idx = i - piv_len
        win_h = highs[idx - piv_len : idx + piv_len + 1]
        win_l = lows[idx - piv_len : idx + piv_len + 1]
        if highs[idx] == np.max(win_h) and np.sum(win_h == highs[idx]) == 1:
            piv_high_price[i] = highs[idx]
        if lows[idx] == np.min(win_l) and np.sum(win_l == lows[idx]) == 1:
            piv_low_price[i] = lows[idx]

    # 3-bar FVG formed at bar i (bull: low[i] > high[i-2], bear: high[i] < low[i-2])
    fvg_dir = np.zeros(n, dtype=np.int8)   # +1 bull, -1 bear
    fvg_top = np.full(n, np.nan, dtype=np.float64)
    fvg_bot = np.full(n, np.nan, dtype=np.float64)
    for i in range(2, n):
        if lows[i] > highs[i - 2]:
            fvg_dir[i] = 1
            fvg_top[i] = lows[i]
            fvg_bot[i] = highs[i - 2]
        elif highs[i] < lows[i - 2]:
            fvg_dir[i] = -1
            fvg_top[i] = lows[i - 2]
            fvg_bot[i] = highs[i]

    return {
        "high": highs,
        "low": lows,
        "close": closes,
        "pdh": pdh,
        "pdl": pdl,
        "session_id": session_id,
        "ts_ns": ts_ns,
        "years": years,
        "piv_high_price": piv_high_price,
        "piv_low_price": piv_low_price,
        "fvg_dir": fvg_dir,
        "fvg_top": fvg_top,
        "fvg_bot": fvg_bot,
    }