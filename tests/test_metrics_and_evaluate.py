"""Hand-checked tests for the reported metrics and benchmarks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import load_config
from src.evaluate import block_bootstrap_ci, run_buy_and_hold, run_scaled_buy_and_hold
from src.metrics import (
    compute_cagr,
    compute_max_drawdown,
    compute_periodic_returns,
    compute_sharpe,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return load_config(str(ROOT / "config.yaml"))


def _series(values, start="2020-01-01", freq="D"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


def test_max_drawdown_is_peak_to_trough():
    assert compute_max_drawdown(_series([100, 120, 90, 130, 117])) == pytest.approx(-0.25)


def test_cagr_of_doubling_over_two_years():
    eq = pd.Series([100.0, 200.0], index=pd.to_datetime(["2020-01-01", "2022-01-01"]))
    assert compute_cagr(eq) == pytest.approx(2 ** (365.25 / 731) - 1)


def test_degenerate_inputs_return_zero():
    assert compute_cagr(_series([100])) == 0.0
    assert compute_max_drawdown(_series([])) == 0.0
    assert compute_sharpe(_series([0.0, 0.0, 0.0])) == 0.0


def test_annual_returns_chain_across_years():
    idx = pd.to_datetime(["2020-01-02", "2020-12-31", "2021-01-04", "2021-12-31"])
    curve = pd.DataFrame({"equity": [100.0, 110.0, 99.0, 121.0]}, index=idx)
    annual, _ = compute_periodic_returns(curve)
    assert annual["return_pct"].tolist() == pytest.approx([0.10, 0.10])


def test_buy_and_hold_pays_costs_on_entry(cfg):
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    market = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    result = run_buy_and_hold(market, cfg, None, None)
    assert result["final_equity"] < cfg["risk"]["initial_capital"]


def test_scaled_buy_and_hold_with_zero_exposure_stays_flat():
    result = run_scaled_buy_and_hold(_series([100, 150, 80]), target_exposure=0.0)
    assert result["final_equity"] == pytest.approx(100.0)
    assert result["max_drawdown"] == 0.0


def test_bootstrap_is_repeatable_and_ordered(cfg):
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300))
    first = block_bootstrap_ci(returns, cfg)
    assert first == block_bootstrap_ci(returns, cfg)
    assert first["cagr_p05"] <= first["cagr_median"] <= first["cagr_p95"]
