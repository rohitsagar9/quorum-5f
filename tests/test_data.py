"""Data integrity and validation gate tests for RELIANCE.NS dataset."""

import pandas as pd
import pytest

from src.data import load_cached_dataset, validate_dataset


def test_cached_dataset_integrity():
    df = load_cached_dataset("config.yaml")
    assert not df.index.has_duplicates
    assert df.index.is_monotonic_increasing
    assert df.index.max() == pd.Timestamp("2026-12-24")
    assert (df["volume"] > 0).all()
    assert not ((df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])).any()
    assert (df["close"].pct_change().abs().dropna() <= 0.15).all()

    sub = df.loc["2012-01-02":]
    assert not sub[["open", "high", "low", "close", "volume", "nifty_close", "vix_close", "delivery_pct"]].isna().any().any()
    assert ((sub["delivery_pct"] >= 0) & (sub["delivery_pct"] <= 100)).all()


def test_validate_rejects_bad_bars():
    idx = pd.to_datetime(["2020-01-01", "2020-01-02"])
    base = pd.DataFrame(
        {
            "open": [100.0, 102.0],
            "high": [103.0, 105.0],
            "low": [99.0, 101.0],
            "close": [101.0, 104.0],
            "volume": [1000.0, 1200.0],
            "nifty_close": [12000.0, 12100.0],
            "vix_close": [14.0, 13.5],
            "delivery_pct": [45.0, 52.0],
        },
        index=idx,
    )
    dup = pd.concat([base.iloc[:1], base.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate"):
        validate_dataset(dup)

    flat = base.copy()
    flat.iloc[1, :4] = 102.0
    with pytest.raises(ValueError, match="Flat"):
        validate_dataset(flat)

    vol0 = base.copy()
    vol0.iloc[1, 4] = 0.0
    with pytest.raises(ValueError, match="Zero or negative volume"):
        validate_dataset(vol0)

    jump = base.copy()
    jump.iloc[1, 3] = 50.0
    with pytest.raises(ValueError, match="15%"):
        validate_dataset(jump)
