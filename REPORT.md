# 5-Factor Trading Decision System — RELIANCE.NS Backtest Report

## 1. Design, Data Audit & Five Factors
**Product & Timing:** `RELIANCE.NS` (selected ex-ante as India's largest listed company by market cap at end-2021), daily bars (`2011-01-03` to `2026-12-24`; `end_date: "2026-12-25"` because `yfinance` `end` is exclusive), long-only (`BUY`, `SELL`, `HOLD`, `STAY OUT`), starting capital `₹10,00,000`, no leverage. **Dividends are excluded** from both strategy and benchmark returns (price returns only). Signals use data through day $t$ close and execute at day $t+1$ open.

**Phase 0 Data Quality (`all_phase0_gates_passed = true`):**
- `3,938` clean trading days (`3,692` from `2012-01-02+`), **0 duplicate dates**, **0 flat bars**, **0 zero-volume bars**, **0 moves `> 15%`**, and **0 missing values** across `open`, `high`, `low`, `close`, `volume`, `nifty_close`, `vix_close`, and `delivery_pct` from `2012-01-02` onward.
- Flat/zero-volume resolution: `2014-04-24`, `2014-10-15`, and `2026-01-15` were verified exchange holidays (including a stale Jan 14 duplicate `sec_bhavdata_full_15012026.csv`) and dropped; `2025-03-18` was patched from official NSE Bhavcopy (`₹1238.80`, `15.75M` volume).
- `35` missing Yahoo index dates across `2011–2026` (`^NSEI` / `^INDIAVIX`) were backfilled verbatim from NSE `ind_close_all` and `PR*.zip` archives (never forward-filled).
- Corporate-action audit vs. NSE Bhavcopy confirmed continuous adjustment across the `2017-09-07` bonus (`0.2286 → 0.4572`), `2020-05-13` rights issue (`0.4572 → 0.4615`), `2023-07-20` Jio Financial demerger (`0.4615 → 0.5000`), and `2024-10-28` bonus (`0.5000 → 1.0000`).

| Factor | Formula (`[-1, +1]`) | Hypothesis |
|---|---|---|
| **F1: Relative Strength** | $\text{clip}(z_{252}(\text{ret}_{63,\text{RELIANCE}} - \text{ret}_{63,\text{NIFTY}}) / 2)$ | Relative leaders continue outperforming over medium horizons. |
| **F2: Trend** | $\text{clip}((\text{close} - \text{SMA}_{100}) / (5 \times \text{ATR}_{14}))$ | Trends persist; ATR scaling normalizes for volatility. |
| **F3: Pullback** | $\text{clip}((50 - \text{RSI}_5) / 30)$, zeroed if positive & $\text{close} < \text{SMA}_{100}$ | Short-term dips recover in uptrends without catching falling knives. |
| **F4: Market Fear** | $\text{clip}(1 - 2 \times \text{pct}_{252}(\text{India VIX}))$ | Elevated VIX signals higher equity tail risk. |
| **F5: Delivery Conviction (Own)** | $\text{clip}\!\left(\frac{\text{deliv\%}_t - \mu_{20,\text{prev}}}{\sigma_{20,\text{prev}}} \cdot \frac{\text{sign}(\text{ret}_t)}{2}\right)$ | Unusual NSE delivery participation aligned with daily return direction distinguishes positional accumulation/distribution from intraday churn. |

**Frozen Rules & Equity Delivery Costs (`frozen` tag `ad525e8` before holdout):**
- Calibrated on `2012–2021` (`70th / 50th` percentiles): `entry_threshold = +0.158725`, `exit_threshold = +0.020474`.
- **Risk:** `1%` planned equity risk per trade (`2 × ATR14` stop; gap-downs fill at open), **30% max position cap (`15%` in half-size mode)**, `8%` drawdown pause (`20` days cooldown + half-size recovery), `10%` starting-capital permanent stop (`<= ₹9,00,000`), `+1.5%` monthly entry cap, `20`-day max hold.
- **Costs (verified NSE equity delivery rates):** `0.1%` STT on **both** buy and sell, `0.015%` buy stamp duty, `0.00297%` NSE transaction charge, `0.0001%` SEBI fee, `18%` GST on NSE+SEBI, `₹16` DP charge per sell, and `0.05%` per-side slippage.

---

## 2. Backtest Performance Across Periods (Dividends Excluded)

| Period | Final Equity (0% cash) | CAGR (0% / 6% cash) | Sharpe (`rf=0%` / `6%`) | Max DD | Days / Avg Capital | Trades (Win%) | Raw Gross PnL | Total Costs | Net PnL | Target Months (+1.5%) | Pauses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (`2012–2021`)** | ₹10,39,369 | +0.39% / +5.96% | +0.18 / -2.24 | -9.99% | 34.7% / 5.2% | 131 (42.7%) | +₹1,02,390 | ₹63,021 | +₹39,369 | 6 | 1 (`2015-12-04`) |
| **Validation (`2022–2023`)** | ₹9,72,341 | -1.40% / +3.94% | -0.45 / -2.36 | -6.65% | 29.4% / 7.9% | 25 (52.0%) | -₹7,258 | ₹20,401 | -₹27,659 | 1 | 0 |
| **Holdout (`2024–2026`, Unseen)** | **₹9,60,910** | **-1.33% / +4.02%** | **-0.43 / -2.35** | **-8.09%** | 27.3% / 7.5% | 30 (50.0%) | -₹12,144 | ₹26,946 | -₹39,090 | 1 | 1 (`2026-12-03`) |
| **Full (`2012–2026`)** | ₹9,97,268 | -0.02% / +5.56% | +0.00 / -2.69 | -9.99% | 32.7% / 4.8% | 189 (44.4%) | +₹86,199 | ₹88,930 | -₹2,732 | 7 | 1 (`2015-12-04`) |

- **Worst Trade (`2012–2026`):** `-5.88%` (`-₹10,940`) in Train; `-4.22%` (`-₹10,850`) in Holdout (bounded by the 30% position cap and `2×ATR14` stops). No `10%` permanent stop ever triggered (`Max DD = -9.99%`).
- **Targets:** The `+1.5%` monthly target hit `6` times in Train, `1` in Validation, and `1` in Holdout. Low capital utilization (`5–8%` avg capital invested) kept equity drawdown tight (`-8.09%` vs Buy & Hold `-27.64%` in Holdout), while single-stock delivery STT/charges (`₹88,930` total over 15 years vs `+₹86,199` gross PnL) absorbed virtually all gross trading profit.

---

## 3. Benchmarks, 1,000 Full-Rule Random Entries, Ablation & Stress (`2024–2026` Holdout)
- **Buy & Hold (100%):** `-1.75%` CAGR (`₹9,50,797`), Sharpe(`6%`) `-0.23`, Max DD **`-27.64%`**. Our frozen system (`-1.33%` CAGR, `-8.09%` Max DD) outperformed 100% Buy & Hold in return and cut drawdown by over 3×.
- **Buy & Hold Scaled by Avg Capital Invested (`7.5%`):** `+0.04%` CAGR (`₹10,03,228`), Sharpe(`6%`) `-3.40`, Max DD `-2.29%`.
- **200-Day SMA Rule (`54.1%` days):** `-0.76%` CAGR (`₹9,79,608`), Sharpe(`6%`) `-0.35`, Max DD `-22.08%`.
- **1,000 Full-Rule Random-Entry Runs (`holdout`, sharing `step_portfolio_day`):** exp `26.2%` (vs `27.3%`), avg trades `59.6` (vs `30`), perm stop `6.3%`; random CAGR median `-2.12%` (`[-3.48%, +0.22%]`), Max DD median `-8.31%`, Sharpe(`6%`) median `-2.81`. **Frozen system ranked at `71.6%`ile CAGR and `77.0%`ile Sharpe against random entries** (and `89.3%`ile CAGR / `90.5%`ile Sharpe `rf=0%` in Training).
- **Block-Bootstrap 90% CI (`2024–2026`):** CAGR `[-4.90%, +1.25%]`, Sharpe(`6%`) `[-3.94, -1.39]`.
- **Cost Stress (`2024–2026`, `1× / 2× / 3×` slippage on top of equity delivery STT):** `-1.33% / -1.63% / -1.35%` CAGR (`₹26,946 / ₹35,932 / ₹41,909` total costs).

### Factor Diagnostics & Leave-One-Factor-Out Ablation
*(Thresholds held fixed at `+0.158725 / +0.020474` when dropping each factor; $\Delta\text{Sharpe} = \text{Sharpe(without)} - \text{Sharpe(baseline)}$, so negative = factor helped.)*
- **Training (`2012–2021`) standalone 5-day non-overlapping Spearman $\rho$ (honestly weak):** `F1` `+0.0076` (`4/10` pos yrs), `F2` `-0.0909` (`1/10`), `F3` `-0.0206` (`6/10`), `F4` `-0.0941` (`3/10`), `F5 Delivery Conviction` `-0.0089` (`5/10`), composite `-0.1024` (`2/10`). Per Gate 3, all factors were reported cleanly with zero sign-flipping.
- **Validation (`2022–2023`) Ablation:** Dropping **`F5 Delivery Conviction`** hurt Validation Sharpe by **`-1.16`** (`CAGR -1.40% → -3.13%`, `Max DD -6.65% → -8.40%`); `F2` (`-0.32`) and `F3` (`-0.22`) also helped, while `F1` (`+0.05`) and `F4` (`+0.11`) hurt slightly.
- **Holdout (`2024–2026`) Ablation:** `F2` (`-1.68`), `F1` (`-1.40`), `F3` (`-0.44`), and `F4` (`-0.24`) all helped Holdout Sharpe, while dropping **`F5 Delivery Conviction`** slightly improved Holdout Sharpe (`+0.20`, CAGR `-1.33% → -0.91%`, trades `30 → 20`).

---

## 4. Limits & Excluded Items
- **Single-Stock Statutory Delivery Costs:** `0.1%` STT on both buy and sell plus brokerage/stamp/GST/DP charges cost `~0.33%` per round-trip (`₹88,930` total over 15 years vs `+₹86,199` gross PnL).
- **Idiosyncratic Single-Stock Risk:** Unlike a broad index ETF, `RELIANCE.NS` carries single-company exposure and `5–8%` average capital utilization under strict `1%` risk + `30%` cap sizing.
- **Excluded:** Dividends (excluded from both strategy and Buy & Hold), ML/black-box weights, post-hoc sign flipping, shorting, intraday/options data, and income tax. Prior `NIFTYBEES` (`quorum`) work disclosed in [AI_LOG.md](AI_LOG.md).
