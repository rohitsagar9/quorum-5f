"""Five causal factors on RELIANCE.NS, each strictly bounded in [-1, 1]."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FACTOR_COLUMNS: list[str] = [
    "f1_rel_strength",
    "f2_trend",
    "f3_pullback",
    "f4_fear",
    "f5_delivery",
]


def compute_atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Causal Average True Range (SMA of True Range over `window` trading days)."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def compute_rsi(close: pd.Series, window: int = 5) -> pd.Series:
    """Causal Wilder-style RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_gain = (avg_gain > 0.0) & (avg_loss == 0.0)
    return rsi.mask(only_gain, 100.0).mask(both_zero, 50.0)


def rolling_zscore(series: pd.Series, window: int = 252) -> pd.Series:
    """Causal trailing z-score over `window` observations."""
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std().replace(0.0, np.nan)
    return (series - mean) / std


def factor_relative_strength(
    close: pd.Series,
    nifty_close: pd.Series,
    rel_window: int = 63,
    z_window: int = 252,
    z_scale: float = 2.0,
) -> pd.Series:
    """F1: Trailing 252-day z-score of (63d stock return - 63d Nifty return) / 2, clipped to [-1, 1]."""
    rel_spread = close.pct_change(rel_window) - nifty_close.pct_change(rel_window)
    return (rolling_zscore(rel_spread, window=z_window) / z_scale).clip(-1.0, 1.0)


def factor_trend(
    close: pd.Series,
    atr: pd.Series,
    sma_window: int = 100,
    atr_scale: float = 5.0,
) -> pd.Series:
    """F2: clip((close - SMA100) / (5 * ATR14), -1, 1)."""
    sma = close.rolling(window=sma_window, min_periods=sma_window).mean()
    denom = (atr_scale * atr).replace(0.0, np.nan)
    return ((close - sma) / denom).clip(-1.0, 1.0)


def factor_pullback(
    close: pd.Series,
    rsi_window: int = 5,
    sma_window: int = 100,
    center: float = 50.0,
    scale: float = 30.0,
) -> pd.Series:
    """F3: clip((50 - RSI5) / 30, -1, 1), with positive scores zeroed when close < SMA100."""
    rsi = compute_rsi(close, window=rsi_window)
    sma = close.rolling(window=sma_window, min_periods=sma_window).mean()
    raw = ((center - rsi) / scale).clip(-1.0, 1.0).where(sma.notna())
    return raw.mask((close < sma) & (raw > 0.0), 0.0)


def factor_market_fear(vix_close: pd.Series, window: int = 252) -> pd.Series:
    """F4: 1 - 2 * 252-day percentile rank of India VIX (high VIX -> negative fear score)."""
    pct = vix_close.rolling(window=window, min_periods=window).rank(pct=True)
    return (1.0 - 2.0 * pct).clip(-1.0, 1.0)


def factor_delivery_conviction(
    close: pd.Series,
    delivery_pct: pd.Series,
    ma_window: int = 20,
    scale: float = 2.0,
) -> pd.Series:
    """F5 (Own factor): ((today's delivery% - prev 20d mean) / prev 20d std) * sign(day_ret) / 2, clipped."""
    prev_deliv = delivery_pct.shift(1)
    prev_mean = prev_deliv.rolling(window=ma_window, min_periods=ma_window).mean()
    prev_std = prev_deliv.rolling(window=ma_window, min_periods=ma_window).std().replace(0.0, np.nan)
    z = (delivery_pct - prev_mean) / prev_std
    day_sign = np.sign(close.pct_change())
    return (z * day_sign / scale).clip(-1.0, 1.0)


def compute_all_factors(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute ATR14 and all 5 causal factors aligned to `df.index`."""
    fcfg = cfg["factors"]
    atr = compute_atr(df, window=int(cfg["risk"]["atr_window"]))

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["sma100"] = df["close"].rolling(
        window=int(fcfg["f2_sma_window"]), min_periods=int(fcfg["f2_sma_window"])
    ).mean()
    out["f1_rel_strength"] = factor_relative_strength(
        df["close"],
        df["nifty_close"],
        rel_window=int(fcfg["f1_rel_window"]),
        z_window=int(fcfg["f1_zscore_window"]),
        z_scale=float(fcfg["f1_zscore_scale"]),
    )
    out["f2_trend"] = factor_trend(
        df["close"],
        atr,
        sma_window=int(fcfg["f2_sma_window"]),
        atr_scale=float(fcfg["f2_atr_scale"]),
    )
    out["f3_pullback"] = factor_pullback(
        df["close"],
        rsi_window=int(fcfg["f3_rsi_window"]),
        sma_window=int(fcfg["f2_sma_window"]),
        center=float(fcfg["f3_rsi_center"]),
        scale=float(fcfg["f3_rsi_scale"]),
    )
    out["f4_fear"] = factor_market_fear(
        df["vix_close"], window=int(fcfg["f4_vix_window"])
    )
    out["f5_delivery"] = factor_delivery_conviction(
        df["close"],
        df["delivery_pct"],
        ma_window=int(fcfg["f5_deliv_ma_window"]),
        scale=float(fcfg["f5_zscore_scale"]),
    )
    return out
