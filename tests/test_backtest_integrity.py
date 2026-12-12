import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from data_loader import load_5m_data
from metrics import compute_metrics
from report import save_trades_csv
from strategy.first_5m_candle import First5mNyParams, run_first_5m_ny
from validation import walk_forward_and_blind_2026


def make_first5m_data(
    high: list[float],
    low: list[float],
    close: list[float],
    opening: list[bool],
) -> dict[str, np.ndarray]:
    size = len(opening)
    return {
        "open": np.array([100.0, 102.0, 100.0, 102.0][:size]),
        "high": np.array(high, dtype=np.float64),
        "low": np.array(low, dtype=np.float64),
        "close": np.array(close, dtype=np.float64),
        "ts_ns": np.arange(size, dtype=np.int64),
        "ny_ymd": np.array([20260102, 20260102, 20260103, 20260103][:size], dtype=np.int32),
        "is_opening_5m": np.array(opening, dtype=bool),
        "is_ny_close_1600": np.zeros(size, dtype=bool),
    }


class BacktestIntegrityTests(unittest.TestCase):
    def test_loader_interprets_parquet_timestamps_as_milliseconds(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "TEST" / "5m"
            data_dir.mkdir(parents=True)
            pl.DataFrame({
                "ts": [1502942400000, 1502942700000],
                "open": [100.0, 101.0],
                "high": [102.0, 103.0],
                "low": [99.0, 100.0],
                "close": [101.0, 102.0],
                "volume": [1.0, 1.0],
            }).write_parquet(data_dir / "bars.parquet")

            loaded = load_5m_data(temp_dir, "TEST")

            self.assertEqual(loaded["ts_utc"][0].year, 2017)
            self.assertEqual(loaded["ts_utc"][0].month, 8)
            self.assertEqual(loaded["ts_utc"][0].day, 17)
            self.assertEqual(loaded.height, 2)

    def test_first5m_fold_halts_after_cumulative_minus_one_r(self) -> None:
        arrays = make_first5m_data(
            high=[101.0, 103.0, 101.0, 103.0],
            low=[99.0, 98.0, 99.0, 101.0],
            close=[101.0, 99.0, 100.0, 102.0],
            opening=[True, False, True, False],
        )

        result = run_first_5m_ny(
            arrays,
            First5mNyParams(fee_rate=0.001),
            max_loss_r=1.0,
        )

        self.assertTrue(result["stopped_at_loss_limit"])
        self.assertEqual(len(result["trades"]), 1)
        self.assertAlmostEqual(result["cumulative_r"], -1.0, places=6)

    def test_first5m_closes_open_trade_at_fold_boundary(self) -> None:
        arrays = make_first5m_data(
            high=[101.0, 103.0],
            low=[99.0, 100.0],
            close=[101.0, 102.0],
            opening=[True, False],
        )

        result = run_first_5m_ny(
            arrays,
            First5mNyParams(fee_rate=0.001),
            end_idx=2,
        )

        self.assertEqual(len(result["trades"]), 1)
        self.assertEqual(result["trades"][0]["reason"], "END_OF_WINDOW")
        self.assertEqual(result["trades"][0]["exit_ts"], 1)

    def test_validation_passes_loss_limit_into_each_period(self) -> None:
        observed_limits: list[float | None] = []

        def runner(arrays, params, start_idx=0, end_idx=None, max_loss_r=None):
            _ = (arrays, start_idx, end_idx)
            observed_limits.append(max_loss_r)
            return {
                "trades": [],
                "final_equity": params.initial_capital,
                "max_drawdown": 0.0,
                "stopped_at_loss_limit": False,
            }

        walk_forward_and_blind_2026(
            arrays={"years": np.array([2025] * 4 + [2026])},
            base_params=First5mNyParams(),
            grid={"target_r": [10.0]},
            train_bars=1,
            test_bars=1,
            step_bars=1,
            runner=runner,
            param_cls=First5mNyParams,
            max_loss_r=1.0,
        )

        self.assertGreater(len(observed_limits), 1)
        self.assertTrue(all(limit is None for limit in observed_limits[0:-1:2]))
        self.assertTrue(all(limit == 1.0 for limit in observed_limits[1:-1:2]))
        self.assertEqual(observed_limits[-1], 1.0)

    def test_empty_trade_export_replaces_old_results_and_metrics_are_json_safe(self) -> None:
        metrics = compute_metrics(
            {"trades": [], "final_equity": 10_000.0, "max_drawdown": 0.0},
            initial_capital=10_000.0,
        )
        self.assertIsNone(metrics["profit_factor"])
        json.dumps(metrics, allow_nan=False)
        winning_metrics = compute_metrics(
            {
                "trades": [{"r_mult": 1.0, "net_pnl": 200.0}],
                "final_equity": 10_200.0,
                "max_drawdown": 0.0,
            },
            initial_capital=10_000.0,
        )
        self.assertIsNone(winning_metrics["profit_factor"])
        json.dumps(winning_metrics, allow_nan=False)

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "trades.csv"
            csv_path.write_text("stale results", encoding="utf-8")
            save_trades_csv([], csv_path)

            self.assertIn("entry_ts", csv_path.read_text(encoding="utf-8"))
            self.assertNotIn("stale results", csv_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
