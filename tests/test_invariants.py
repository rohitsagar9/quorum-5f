"""Integration and invariant tests on the committed data and frozen config."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.backtest import run_backtest
from src.engine import calibrate_thresholds, compute_composite, decide_action
from src.factors import FACTOR_COLUMNS, compute_all_factors
from src.risk import calculate_position_size, compute_sell_costs

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
ENTRY = CFG["engine"]["entry_threshold"]
EXIT = CFG["engine"]["exit_threshold"]
HOLDOUT_START = "2024-01-01"


@pytest.fixture(scope="module")
def market():
    df = pd.read_csv(ROOT / "data" / "market_dataset.csv", parse_dates=["date"])
    return df.set_index("date")


@pytest.fixture(scope="module")
def factors(market):
    return compute_all_factors(market, CFG)


@pytest.fixture(scope="module")
def full(market, factors):
    return run_backtest(market, factors, CFG, ENTRY, EXIT, start_date="2012-01-01")


def test_committed_data_is_clean(market):
    assert market.index.is_monotonic_increasing and market.index.is_unique
    assert not market[["open", "high", "low", "close", "delivery_pct"]].isna().any().any()
    assert (market["volume"] > 0).all()
    assert (market["high"] >= market[["open", "close", "low"]].max(axis=1) - 1e-6).all()
    assert (market["low"] <= market[["open", "close", "high"]].min(axis=1) + 1e-6).all()


def test_factor_scores_stay_in_bounds(factors):
    scores = factors[FACTOR_COLUMNS].dropna()
    assert not scores.empty
    assert scores.min().min() >= -1.0 and scores.max().max() <= 1.0


@pytest.mark.parametrize("cut", [600, 2000, 3500])
def test_future_rows_never_change_past_factors(market, factors, cut):
    part = compute_all_factors(market.iloc[:cut], CFG)
    pd.testing.assert_frame_equal(part, factors.iloc[:cut])


def test_frozen_thresholds_come_from_training_data_only(factors):
    train = compute_composite(factors).loc["2012-01-01":"2021-12-31"]
    entry, exit_ = calibrate_thresholds(train)
    assert entry == pytest.approx(ENTRY, abs=1e-5)
    assert exit_ == pytest.approx(EXIT, abs=1e-5)


def test_entries_fill_at_the_day_after_a_buy_signal(market, full):
    signals = full.decisions.set_index("date")["action"]
    dates = [d.strftime("%Y-%m-%d") for d in full.equity_curve.index]
    for trade in full.trades.itertuples():
        previous = dates[dates.index(trade.entry_date) - 1]
        assert signals[previous] == "BUY"
        assert trade.entry_raw_open == pytest.approx(market.loc[trade.entry_date, "open"])


def test_position_cap_holds_on_every_real_trade(full):
    equity = full.equity_curve["equity"]
    cap = CFG["risk"]["max_position_pct"]
    for trade in full.trades.itertuples():
        before = equity.loc[: pd.Timestamp(trade.entry_date)].iloc[:-1]
        prior = before.iloc[-1] if len(before) else CFG["risk"]["initial_capital"]
        assert trade.shares * trade.entry_raw_open <= cap * prior + 1e-6


def test_equity_and_cash_stay_consistent(full):
    curve = full.equity_curve
    assert np.allclose(curve["equity"], curve["cash"] + curve["shares"] * curve["close"])
    assert (curve["cash"] >= -1e-6).all()
    flat = curve["shares"] == 0
    exits = pd.to_datetime(full.trades["exit_date"])
    ledger = pd.Series(full.trades["net_pnl"].to_numpy(), index=exits).groupby(level=0).sum()
    realised = ledger.reindex(curve.index, fill_value=0.0).cumsum()
    expected = CFG["risk"]["initial_capital"] + realised
    assert np.allclose(curve.loc[flat, "equity"], expected[flat])


def test_frozen_holdout_result_is_reproducible(market, factors):
    res = run_backtest(market, factors, CFG, ENTRY, EXIT, start_date=HOLDOUT_START)
    assert res.equity_curve["equity"].iloc[-1] == pytest.approx(960909.82, abs=1.0)


def test_config_change_takes_effect(market, factors, full):
    tighter = copy.deepcopy(CFG)
    tighter["risk"]["max_position_pct"] = 0.10
    res = run_backtest(market, factors, tighter, ENTRY, EXIT, start_date="2012-01-01")
    assert res.trades["shares"].iloc[0] < full.trades["shares"].iloc[0]


def test_impossible_entry_threshold_means_no_trades(market, factors):
    res = run_backtest(market, factors, CFG, entry_threshold=1.01, exit_threshold=EXIT)
    assert res.trades.empty
    assert res.equity_curve["equity"].iloc[-1] == CFG["risk"]["initial_capital"]


@pytest.mark.parametrize("atr, price", [(np.nan, 100.0), (0.0, 100.0), (5.0, np.nan)])
def test_bad_inputs_give_zero_quantity(atr, price):
    assert calculate_position_size(1e6, 1e6, price, atr, CFG["risk"], CFG["costs"]) == 0


def test_sell_costs_include_dp_charge_and_no_stamp_duty():
    cost = compute_sell_costs(10, 1000.0, CFG["costs"])
    assert cost.dp_charge == CFG["costs"]["dp_charge_sell_inr"]
    assert cost.stamp_duty == 0.0


def test_blocked_entry_explains_why():
    scores = dict.fromkeys(FACTOR_COLUMNS, 0.9)
    decision = decide_action(scores, 0.9, False, ENTRY, EXIT, "drawdown pause")
    assert decision.action == "STAY OUT"
    assert "drawdown pause" in decision.reason
