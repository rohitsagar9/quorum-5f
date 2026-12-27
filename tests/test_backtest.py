"""Hand-calculated backtest execution & equity-delivery cost verification test."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import run_backtest
from src.risk import compute_buy_costs, compute_sell_costs


def test_hand_calculated_trade_with_equity_delivery_costs():
    dates = pd.bdate_range("2022-01-03", periods=4)
    market_df = pd.DataFrame(
        {
            "open": [1000.0, 1000.0, 1100.0, 1100.0],
            "high": [1010.0, 1050.0, 1110.0, 1110.0],
            "low": [990.0, 995.0, 1080.0, 1090.0],
            "close": [1000.0, 1040.0, 1090.0, 1100.0],
            "volume": [1e6] * 4,
            "nifty_close": [17000.0] * 4,
            "vix_close": [16.0] * 4,
            "delivery_pct": [50.0] * 4,
        },
        index=dates,
    )
    factors_df = pd.DataFrame(
        {
            "atr14": [10.0, 10.0, 10.0, 10.0],
            "sma100": [950.0] * 4,
            "f1_rel_strength": [0.8, -0.8, 0.0, 0.0],
            "f2_trend": [0.8, -0.8, 0.0, 0.0],
            "f3_pullback": [0.8, -0.8, 0.0, 0.0],
            "f4_fear": [0.8, -0.8, 0.0, 0.0],
            "f5_delivery": [0.8, -0.8, 0.0, 0.0],
        },
        index=dates,
    )
    cfg = {
        "risk": {
            "initial_capital": 1_000_000.0,
            "atr_window": 14,
            "stop_atr_mult": 2.0,
            "risk_per_trade_pct": 0.01,
            "max_position_pct": 0.30,
            "drawdown_pause_pct": 0.08,
            "drawdown_pause_days": 20,
            "overall_max_loss_pct": 0.10,
            "monthly_target_pct": 0.50,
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

    res = run_backtest(market_df, factors_df, cfg, entry_threshold=0.5, exit_threshold=0.0)
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]

    # Day 0 triggers BUY (composite +0.8 >= 0.5); Day 1 open=1000, ATR=10 -> risk qty=500, capped at 30% = 300 shares
    assert tr["shares"] == 300
    buy_fill = 1000.0 * 1.0005
    sell_fill = 1100.0 * 0.9995
    bc = compute_buy_costs(300, 1000.0, cfg["costs"])
    sc = compute_sell_costs(300, 1100.0, cfg["costs"])
    expected_net = (sell_fill - buy_fill) * 300 - bc.explicit_total - sc.explicit_total

    assert tr["entry_price"] == pytest.approx(buy_fill, rel=1e-12)
    assert tr["exit_price"] == pytest.approx(sell_fill, rel=1e-12)
    assert tr["net_pnl"] == pytest.approx(expected_net, rel=1e-9)
    assert res.equity_curve["equity"].iloc[-1] == pytest.approx(1_000_000.0 + expected_net, rel=1e-9)
