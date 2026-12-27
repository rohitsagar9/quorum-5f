"""Tests for 30% cap, gap-down stops, drawdown pause recovery, permanent stop, monthly cap, and time exit."""

import pandas as pd
import pytest

from src.risk import RiskManager, calculate_position_size, compute_buy_costs


def _cfg():
    return {
        "risk": {
            "initial_capital": 1_000_000.0,
            "atr_window": 14,
            "stop_atr_mult": 2.0,
            "risk_per_trade_pct": 0.01,
            "max_position_pct": 0.30,
            "drawdown_pause_pct": 0.08,
            "drawdown_pause_days": 20,
            "overall_max_loss_pct": 0.10,
            "monthly_target_pct": 0.015,
            "max_hold_days": 20,
        },
        "costs": {
            "stt_buy_pct": 0.001,
            "stt_sell_pct": 0.001,
            "stamp_duty_buy_pct": 0.00015,
            "exchange_charge_pct": 0.0000297,
            "sebi_fee_pct": 0.000001,
            "gst_pct": 0.18,
            "dp_charge_sell_inr": 16.0,
            "slippage_pct": 0.0005,
        },
    }


def test_position_cap_30pct_full_and_15pct_half_size():
    c = _cfg()
    # Small ATR=1.0 -> raw risk budget qty = 10000/2 = 5000 shares (notional 50L), capped at 30% = 300 shares at 1000
    qty_full = calculate_position_size(1_000_000.0, 1_000_000.0, 1000.0, 1.0, c["risk"], c["costs"], half_size_mode=False)
    qty_half = calculate_position_size(1_000_000.0, 1_000_000.0, 1000.0, 1.0, c["risk"], c["costs"], half_size_mode=True)
    assert qty_full == 300
    assert qty_half == 150


def test_stop_gap_down_fills_at_open():
    rm = RiskManager.from_config(_cfg()["risk"])
    rm.on_entry(1000.0, atr14=20.0, stop_atr_mult=2.0)  # stop=960
    assert rm.check_intraday_stop(day_open=930.0, day_low=925.0) == pytest.approx(930.0)
    assert rm.check_intraday_stop(day_open=990.0, day_low=955.0) == pytest.approx(960.0)
    assert rm.check_intraday_stop(day_open=990.0, day_low=965.0) is None


def test_drawdown_pause_and_recovery_no_immediate_retrigger():
    rm = RiskManager.from_config(_cfg()["risk"])
    d0 = pd.Timestamp("2022-01-03")
    rm.start_of_day(d0, 1_000_000.0)
    rule, _ = rm.end_of_day(d0, 915_000.0, in_position=True)  # -8.5% -> triggers pause
    assert rule == "DRAWDOWN_PAUSE_EXIT"
    assert len(rm.pause_events) == 1
    assert rm.half_size_mode

    for k in range(1, 21):
        rm.end_of_day(d0 + pd.Timedelta(days=k), 915_000.0, in_position=False)
    assert rm.entry_block_reason() is None
    rm.end_of_day(d0 + pd.Timedelta(days=25), 914_000.0, in_position=True)
    assert len(rm.pause_events) == 1  # No spurious immediate re-pause after reset
    assert rm.half_size_mode
    rm.end_of_day(d0 + pd.Timedelta(days=30), 1_010_000.0, in_position=False)
    assert not rm.half_size_mode


def test_overall_permanent_stop_monthly_cap_and_20d_exit():
    rm = RiskManager.from_config(_cfg()["risk"])
    d = pd.Timestamp("2022-03-01")
    rm.start_of_day(d, 1_000_000.0)
    rm.end_of_day(d, 1_016_000.0, in_position=False)
    assert "monthly" in rm.entry_block_reason()

    rm.on_entry(1000.0, atr14=10.0, stop_atr_mult=2.0)
    for k in range(1, 20):
        rule, _ = rm.end_of_day(d + pd.Timedelta(days=k), 1_016_000.0, in_position=True)
        assert rule is None
    rule20, _ = rm.end_of_day(d + pd.Timedelta(days=20), 1_016_000.0, in_position=True)
    assert rule20 == "TIME_EXIT_20D"

    rule_perm, _ = rm.end_of_day(pd.Timestamp("2022-04-01"), 899_000.0, in_position=True)
    assert rule_perm == "PERMANENT_STOP"
    assert rm.permanent_stop


def test_equity_delivery_stt_charged_on_buy():
    c = _cfg()["costs"]
    bc = compute_buy_costs(100, 1000.0, c)
    fill = 1000.0 * 1.0005
    expected_stt = 100 * fill * 0.001
    assert bc.stt == pytest.approx(expected_stt, rel=1e-12)
