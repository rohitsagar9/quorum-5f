# One-Page Summary — RELIANCE.NS 5-Factor System

## Design
A long-only daily system on `RELIANCE.NS` (India's largest listed company at end-2021; `2011-01-03` to `2026-12-24`, `end_date: "2026-12-25"` exclusive; dividends excluded), starting with `₹10,00,000`. It equal-weights five causal `[-1, +1]` factors: **F1 Relative Strength** (252d z-score of 63d spread vs `^NSEI`), **F2 Trend** (`(close - SMA100)/(5×ATR14)`), **F3 Pullback** (`(50 - RSI5)/30`, zeroed in downtrends), **F4 Market Fear** (252d India VIX percentile), and **F5 Delivery Conviction** (own factor: `((delivery% - prev_20d_mean)/prev_20d_std) × sign(ret) / 2`). Training `70th/50th` percentiles (`+0.1587 / +0.0205` on `2012–2021`) issue `BUY`, `SELL`, `HOLD`, or `STAY OUT` filled at next open. Risk rules enforce `1%` risk per trade (`2×ATR14` stop, gaps at open), **30% position cap**, `8%` drawdown exit + 20-day pause + half-size mode (fired `2015-12-04` and `2026-12-03`), `10%` starting-capital permanent stop, `+1.5%` monthly cap, 20-day exit, and NSE delivery costs (`0.1%` STT buy and sell, `0.015%` stamp, NSE/SEBI/GST, `₹16` DP, `0.05%` slippage).

## Backtest Results (Frozen Tag `ad525e8`)
- **Train (`2012–2021`):** `₹10,39,369` (`+0.39%` CAGR, `+5.96%` with 6% cash), `-9.99%` Max DD, 131 trades (`42.7%` win), `+₹1,02,390` gross vs `₹63,021` costs, `89.3%`ile vs 1,000 random entries.
- **Validation (`2022–2023`):** `₹9,72,341` (`-1.40%` CAGR, `+3.94%` cash), `-6.65%` Max DD, 25 trades (`52.0%` win). Dropping F5 Delivery hurt Sharpe by `-1.16`.
- **Holdout (`2024–2026`, Unseen Once):** **`₹9,60,910` (`-1.33%` CAGR, `+4.02%` cash), `-8.09%` Max DD**, Sharpe `-0.43` (`0%`) / `-2.35` (`6%`), 30 trades (`50.0%` win). Outperformed 100% Buy & Hold (`-1.75%` CAGR, `-27.64%` Max DD) and ranked **`71.6%`ile CAGR / `77.0%`ile Sharpe** vs random runs (`-2.12%` median), though lagged Buy & Hold scaled to `7.5%` avg capital (`+0.04%` CAGR).

## Limits & What Was Left Out
Double-sided equity delivery STT (`0.1%` each side) drove `₹88,930` total costs over `2012–2026`, consuming `+₹86,199` gross PnL (`-₹2,732` net). All five factors had weak standalone training CIs, and `F5` helped Validation (`-1.16` ΔSharpe) but slightly hurt Holdout (`+0.20`). We excluded dividends, ML weights, post-hoc sign flipping, shorting, intraday/options data, and income tax to preserve simplicity and causality.

## AI Log
Prior `NIFTYBEES` system (`quorum`) was built first and retained as backup. AI wrote data, factor, risk, shared-step backtest, CI, dashboard, and tests. **Caught/fixed:** float-to-int `volume` bug, `factor_pullback` returning `1.0` during `SMA100` warmup, stale `2026-01-15` holiday file (`DATE1=14-Jan-2026`), legacy `Pr020112.csv` parser crash, 35 missing Yahoo index dates (backfilled from NSE archives), and slow numpy/strftime loops (`train_val` sped up to `1m 03s`). **Rejected:** flipping weak training factor signs before holdout.
