# One-Page Summary — RELIANCE.NS 5-Factor System

## Design
A long-only daily system on `RELIANCE.NS` (India's largest listed company at end-2021; `2011-01-03` to `2026-12-24`, `end_date: "2026-12-25"` exclusive; dividends excluded), starting with `₹10,00,000`. It equal-weights five causal `[-1, +1]` factors: **F1 Relative Strength** (252d z-score of 63d spread vs `^NSEI`), **F2 Trend** (`(close - SMA100)/(5×ATR14)`), **F3 Pullback** (`(50 - RSI5)/30`, zeroed in downtrends), **F4 Market Fear** (252d India VIX percentile), and **F5 Delivery Conviction** (own factor: `((delivery% - prev_20d_mean)/prev_20d_std) × sign(ret) / 2`). Training `70th/50th` percentiles (`+0.1587 / +0.0205` on `2012–2021`) issue `BUY`, `SELL`, `HOLD`, or `STAY OUT` filled at next open. Risk rules enforce `1%` planned stop risk (`2×ATR14` stop, gaps at open), **30% position cap**, `8%` drawdown exit + 20-day pause + half-size mode (fired `2015-12-04` and `2026-12-03`), `10%` starting-capital permanent stop, `+1.5%` monthly cap, 20-day exit, and NSE delivery costs (`0.1%` STT buy and sell, `0.015%` stamp, NSE/SEBI/GST, `₹16` DP, `0.05%` slippage).

## Backtest Results (Frozen Tag `ad525e8`)
- **Train (`2012–2021`):** `₹10,39,369` (`+0.39%` CAGR, `+5.96%` with 6% cash), `-9.99%` Max DD, 131 trades (`42.7%` win).
- **Validation (`2022–2023`):** `₹9,72,341` (`-1.40%` CAGR, `+3.94%` cash), `-6.65%` Max DD, 25 trades (`52.0%` win). `F5` helped only in Validation (`+1.72pp` CAGR, `+1.16` Sharpe).
- **Holdout (`2024–2026`, Unseen Once):** **`₹9,60,910` (`-1.33%` CAGR, `+4.02%` cash), `-8.09%` Max DD**, Sharpe `-0.43` (`0%`) / `-2.35` (`6%`), 30 trades (`50.0%` win). Beat `100%` Buy & Hold (`-1.75%` CAGR, `-27.64%` Max DD), **lost to `7.5%` capital-scaled Buy & Hold (`+0.04%` CAGR, `-2.29%` Max DD)**, and ranked `71.6%`ile vs 1,000 random runs (caveat: random averaged `59.6` vs `30` trades).

## Limits & What Was Left Out
Double-sided equity delivery STT (`0.1%` each side) drove `₹88,930` total costs over `2012–2026`, wiping out `+₹86,199` gross PnL (`-₹2,732` net). On training data the composite signal was weak and slightly negative (`-0.10` 5-day correlation, `2/10` positive years); `F5` helped only in Validation (`1/3` periods), and `7/30` Holdout stopped trades lost `-1.01%` to `-1.07%` net after fees on top of `1%` pre-cost risk. We excluded dividends, ML weights, post-hoc sign flipping, shorting, intraday/options data, and income tax.

## AI Log
AI wrote pipeline, dashboard, CI, and docs. **Caught/fixed:** float `volume` cast, `factor_pullback` warmup bug, stale `2026-01-15` duplicate file, `Pr020112.csv` parser crash, 35 missing Yahoo index dates (backfilled from NSE archives), and fast list loops (`~1m 10s` full run). Second AI (Claude) added invariant/metric tests and lint fixes (`41` passing tests, outputs unchanged). **Rejected:** flipping weak training signs and searching for a new factor post-holdout (overfitting).
