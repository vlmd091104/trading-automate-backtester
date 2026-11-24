from dataclasses import dataclass, field
from engine import BacktestParams


@dataclass
class ExperimentConfig:
    data_root: str = "."
    symbols: list[str] = field(default_factory=lambda: ["BTCUSDT"])
    timeframe: str = "5m"
    blind_year: int = 2026
    train_bars: int = 50_000
    test_bars: int = 15_000
    step_bars: int = 15_000
    base_params: BacktestParams = field(default_factory=BacktestParams)
    param_grid: dict[str, list] = field(
        default_factory=lambda: {
            "piv_len": [3],
            "rr_target": [2.0],
            "sl_buffer_pct": [0.001],
            "max_risk_pct_px": [0.0],
            "close_eod": [True],
        }
    )