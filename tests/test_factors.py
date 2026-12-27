"""Tests for causal factors, exact Delivery Conviction formula, and no-lookahead truncation."""

import numpy as np
import pandas as pd
import pytest

from src.data import load_cached_dataset, load_config
from src.factors import (
    FACTOR_COLUMNS,
    compute_all_factors,
    factor_delivery_conviction,
    factor_pullback,
)


def test_delivery_conviction_exact_formula():
    idx = pd.bdate_range("2020-01-01", periods=30)
    close = pd.Series([100.0 + i for i in range(25)] + [120.0, 118.0, 122.0, 122.0, 125.0], index=idx)
    deliv = pd.Series([40.0 + (i % 5) for i in range(30)], index=idx)
    scores = factor_delivery_conviction(close, deliv, ma_window=20, scale=2.0)

    # Check index 26 manually: down day (118 < 120 -> sign -1), mean/std strictly from prior 20 days [6..25]
    prev20 = deliv.iloc[6:26]
    z = (deliv.iloc[26] - prev20.mean()) / prev20.std()
    expected = float(np.clip(z * (-1.0) / 2.0, -1.0, 1.0))
    assert scores.iloc[26] == pytest.approx(expected, rel=1e-12)

    # Flat return day (idx 28: 122 -> 122) -> sign == 0 -> score == 0.0
    assert scores.iloc[28] == pytest.approx(0.0)


def test_pullback_zeroed_in_downtrend():
    idx = pd.bdate_range("2020-01-01", periods=130)
    close = pd.Series(np.linspace(200.0, 100.0, 130), index=idx)
    pb = factor_pullback(close, rsi_window=5, sma_window=100)
    assert (pb.dropna() <= 0.0).all()


def test_no_lookahead_truncation_invariance_real_data():
    cfg = load_config("config.yaml")
    df = load_cached_dataset("config.yaml")
    full_f = compute_all_factors(df, cfg)
    trunc_f = compute_all_factors(df.iloc[:-25], cfg)

    for col in FACTOR_COLUMNS + ["atr14", "sma100"]:
        s_full = full_f[col].iloc[:-25]
        s_trunc = trunc_f[col]
        valid = s_full.notna() & s_trunc.notna()
        assert valid.sum() > 3000
        assert np.allclose(s_full[valid], s_trunc[valid], atol=1e-12)

    for col in FACTOR_COLUMNS:
        vals = full_f[col].dropna()
        assert (vals >= -1.0 - 1e-12).all() and (vals <= 1.0 + 1e-12).all()
