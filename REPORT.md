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
- **Costs (verified NSE equity delivery rates):** `0.1%` STT on **both** buy and sell, `0.015%` buy stamp duty, `0.00297%` NSE transaction charge, `0.0001%` SEBI fee, `18%` GST on NSE+SEBI, `₹16` DP charge per sell, and `0.05%` per-side slippage.

---

## 2. Factor Scorecard (`outputs/*/ablation.csv`)
Contribution of each factor holding thresholds fixed at `+0.158725 / +0.020474`: $\text{Added CAGR} = \text{CAGR}_{\text{baseline}} - \text{CAGR}_{\text{without}}$ and $\text{Added Sharpe} = \text{Sharpe}_{\text{baseline}} - \text{Sharpe}_{\text{without}}$ (positive = factor helped).

| Factor | Train (`2012–2021`)<br>CAGR / Sharpe | Validation (`2022–2023`)<br>CAGR / Sharpe | Holdout (`2024–2026`)<br>CAGR / Sharpe | Helped In | Verdict |
|---|---:|---:|---:|---:|---|
| **F2: Trend** | `+0.16pp` / `+0.72` | `+0.42pp` / `+0.32` | `+1.38pp` / `+1.68` | **3 of 3** | Consistent positive contributor across every period. |
| **F1: Relative Strength** | `+0.18pp` / `+0.18` | `-0.15pp` / `-0.05` | `+1.62pp` / `+1.40` | **2 of 3** | Strongest Holdout driver; mild drag in Validation. |
| **F4: Market Fear** | `+0.66pp` / `+0.62` | `-0.65pp` / `-0.11` | `+0.06pp` / `+0.24` | **2 of 3** | Helped in Train and marginally in Holdout; hurt Validation. |
| **F3: Pullback** | `-0.49pp` / `-0.54` | `+1.12pp` / `+0.22` | `+0.76pp` / `+0.44` | **2 of 3** | Helped both out-of-sample windows after hurting Train. |
| **F5: Delivery Conviction (Own)** | `-0.08pp` / `-0.29` | `+1.72pp` / `+1.16` | `-0.42pp` / `-0.20` | **1 of 3** | **Helped only in Validation**; slightly hurt Train and Holdout. |

*Training-only 5-day non-overlapping Spearman $\rho$ (`outputs/factor_tests/summary.csv`): `F1` `+0.0076` (`4/10` pos yrs), `F2` `-0.0909` (`1/10`), `F3` `-0.0206` (`6/10`), `F4` `-0.0941` (`3/10`), `F5` `-0.0089` (`5/10`), composite `-0.1024` (`2/10`). Per rule, no factor signs were flipped.*

---

## 3. Profit by Period & Year-by-Year Comparison (Dividends Excluded)

| Period | Final Equity (0% cash) | CAGR (0% / 6% cash) | Sharpe (`rf=0%` / `6%`) | Max DD | Avg Capital | Trades (Win%) | Raw Gross PnL | Total Costs | Net PnL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (`2012–2021`)** | ₹10,39,369 | +0.39% / +5.96% | +0.18 / -2.24 | -9.99% | 5.2% | 131 (42.7%) | +₹1,02,390 | ₹63,021 | +₹39,369 |
| **Validation (`2022–2023`)** | ₹9,72,341 | -1.40% / +3.94% | -0.45 / -2.36 | -6.65% | 7.9% | 25 (52.0%) | -₹7,258 | ₹20,401 | -₹27,659 |
| **Holdout (`2024–2026`, Unseen)** | **₹9,60,910** | **-1.33% / +4.02%** | **-0.43 / -2.35** | **-8.09%** | **7.5%** | **30 (50.0%)** | **-₹12,144** | **₹26,946** | **-₹39,090** |
| **Full (`2012–2026`)** | ₹9,97,268 | -0.02% / +5.56% | +0.00 / -2.69 | -9.99% | 4.8% | 189 (44.4%) | +₹86,199 | ₹88,930 | -₹2,732 |

- **Holdout Benchmark Comparison (Both Scales):** In `2024–2026`, the frozen system (`-1.33%` CAGR, `-8.09%` Max DD) **beat `100%` Buy & Hold (`-1.75%` CAGR, `-27.64%` Max DD)** in return and cut drawdown more than 3×, **but lost to `7.5%` capital-scaled Buy & Hold (`+0.04%` CAGR, `-2.29%` Max DD)** and to the `200-Day SMA` rule (`-0.76%` CAGR, `-22.08%` Max DD).
- **1,000 Full-Rule Random Entries (`holdout/summary.json`) & Caveat:** Random entries yielded `-2.12%` median CAGR (`[-3.48%, +0.22%]`, system **`71.6%`ile**), `-8.31%` median Max DD (`56.8%`ile), and `-2.81` median Sharpe (`77.0%`ile). **Comparability caveat:** Random-entry runs averaged **`59.6` trades** versus the system's **`30` trades** (`246.8` vs `131` in Train; `48.6` vs `25` in Validation), so despite matching time exposure (`26.2%` vs `27.3%`), random runs incurred roughly double the double-sided equity transaction turnover and are not perfectly matched.
- **Block Bootstrap & Cost Stress (`holdout`):** 90% CI CAGR `[-4.90%, +1.25%]`, Sharpe(`6%`) `[-3.94, -1.39]`; `1×/2×/3×` slippage CAGR `-1.33% / -1.63% / -1.35%`.

### Year-by-Year Breakdown (`outputs/full` Continuous Equity Path & Standalone Sub-Periods)

| Year (Window) | System Return | System Max DD | Trades (Exit Yr) | Win Rate | Buy & Hold (`100%`) | Buy & Hold (`4.8%` Full Cap) | Standalone Period Return (B&H `100%` / Capital-Scaled) |
|---|---:|---:|---:|---:|---:|---:|---|
| `2012` (Train) | +2.09% | -3.27% | 10 | 30.0% | +18.82% | +0.97% | +2.09% (`+18.82%` / `+1.06%`) |
| `2013` (Train) | -2.13% | -4.77% | 8 | 50.0% | +6.63% | +0.47% | -2.13% (`+6.63%` / `+0.52%`) |
| `2014` (Train) | -2.81% | -3.08% | 11 | 45.5% | -0.45% | +0.10% | -2.81% (`-0.45%` / `+0.11%`) |
| `2015` (Train) | -0.75% | -3.78% | 9 | 33.3% | +13.85% | +0.79% | -0.75% (`+13.85%` / `+0.86%`) |
| `2016` (Train) | -1.50% | -2.49% | 15 | 13.3% | +6.68% | +0.41% | -1.50% (`+6.68%` / `+0.45%`) |
| `2017` (Train) | +2.66% | -1.45% | 23 | 52.2% | +70.18% | +2.71% | +2.66% (`+70.18%` / `+2.96%`) |
| `2018` (Train) | -0.39% | -1.78% | 9 | 33.3% | +21.74% | +1.10% | -0.39% (`+21.74%` / `+1.20%`) |
| `2019` (Train) | +1.19% | -0.81% | 15 | 53.3% | +35.03% | +1.60% | +1.19% (`+35.03%` / `+1.75%`) |
| `2020` (Train) | +3.54% | -1.11% | 15 | 53.3% | +32.37% | +1.84% | +3.54% (`+32.37%` / `+2.01%`) |
| `2021` (Train) | +2.19% | -1.26% | 16 | 50.0% | +19.28% | +0.99% | +2.19% (`+19.28%` / `+1.08%`) |
| `2022` (Val) | -2.02% | -2.84% | 13 | 46.2% | +7.56% | +0.51% | -3.60% (`+5.96%` / `+0.71%`) |
| `2023` (Val) | +0.43% | -1.38% | 13 | 53.8% | +9.95% | +0.52% | +0.86% (`+9.94%` / `+0.86%`) |
| `2024` (Holdout) | +1.11% | -1.14% | 6 | 66.7% | -5.96% | -0.18% | +2.18% (`-6.15%` / `-0.30%`) |
| `2025` (Holdout) | -1.21% | -2.40% | 20 | 55.0% | +29.20% | +1.31% | -2.40% (`+29.17%` / `+2.08%`) |
| `2026` (Holdout) | -2.37% | -2.58% | 6 | 0.0% | -21.75% | -1.03% | -3.64% (`-21.74%` / `-1.63%`) |

![Equity Curves — System vs 100% Buy & Hold vs Capital-Scaled Buy & Hold](assets/equity_curves.png)
![Drawdown Curves — System vs 100% Buy & Hold vs Capital-Scaled Buy & Hold](assets/drawdown_curves.png)

---

## 4. Results vs. Targets & Limits (`config.yaml` Audit)

| Config Target / Limit | Rule (`config.yaml`) | Actual Observed Result (`outputs/*/summary.json`, `trades.csv`) | Status |
|---|---|---|---|
| **Starting Capital** | `initial_capital = ₹10,00,000` | Enforced across every standalone period (`₹10,00,000` initial equity). | **Met** |
| **ATR Stop Rule** | `atr_window = 14`, `stop_atr_mult = 2.0` | Every position carried a hard `entry - 2 × ATR14` stop; gap-downs fill at open. | **Met** |
| **Max Position Cap** | `max_position_pct = 0.30` (`15%` half-size) | Never exceeded (`shares × raw_open <= 0.30 × prior_equity` verified across all `189` trades). | **Met** |
| **Max Loss per Trade** | `risk_per_trade_pct = 0.01` (`1%` planned risk) | **Pre-cost 1% stop distance met**; **net realized loss exceeded `1.00%` of equity at entry** (`-1.01%` to **`-1.08%`**) on `8/131` Train (`max -₹10,940.06` on `2012-10-05`), `6/25` Validation (`max -₹10,635.84` on `2022-05-04`), and `7/30` Holdout (`max -₹10,849.72` on `2025-03-20`) trades. **Why:** `calculate_position_size` budgets `1%` against `2 × ATR14` *before* transaction fees; when stopped, `0.1%` buy+sell STT, stamp/exchange/SEBI/GST, `₹16` DP, and `0.05%` per-side slippage add `~0.05–0.08%` of equity (plus slight gap-downs, e.g., `2025-07-22 → 2025-07-29` filling at `₹1,383.00` vs stop `₹1,383.64`, or `2024-04-24 → 2024-05-07` `COMPOSITE_EXIT` at `₹1,415.97` near stop `₹1,413.78`). | **Pre-cost Met; Net Exceeded (`-1.08%` max)** |
| **Drawdown Pause** | `drawdown_pause_pct = 0.08`, `drawdown_pause_days = 20` | Fired on **`2015-12-04`** (Train/Full: `₹9,64,180` vs peak `₹10,48,440`, `-8.04%` DD) and **`2026-12-03`** (Holdout: `₹9,61,317` vs peak `₹10,45,476`, `-8.05%` DD), flattening and pausing entries for 20 days + halving size. | **Met** |
| **Overall Permanent Stop** | `overall_max_loss_pct = 0.10` (`<= ₹9,00,000` vs start) | Never triggered; lowest equity observed was `₹9,43,738.11` (`2017-02-10` in Train/Full), `₹9,48,734.70` (Validation), and `₹9,60,909.82` (Holdout). | **Met** |
| **Monthly Profit Target** | `monthly_target_pct = 0.015` (`+1.5%` / month) | Hit in `6` months (Train), `1` (Validation), `1` (Holdout), `7` (Full); blocked further entries for the rest of each triggered month. | **Rule Met; Target Rarely Hit (`1/36` Holdout mos)** |
| **Max Hold Period** | `max_hold_days = 20` | Verified `max(hold_days) == 20` across all periods (`19` time exits in Train, `4` Validation, `4` Holdout). | **Met** |

---

## 5. Limits & Excluded Items
- **Single-Stock Statutory Delivery Costs:** Double-sided `0.1%` STT plus stamp/fees/DP/slippage cost `₹88,930` over 15 years, wiping out `+₹86,199` raw gross PnL (`-₹2,732` net).
- **Idiosyncratic Stock Risk & Cash Drag:** Strict `1%` ATR risk + `30%` cap left `92–95%` in cash (`4.8%–7.9%` average capital invested).
- **Excluded:** Dividends (excluded from both strategy and Buy & Hold), ML/black-box weights, post-hoc sign flipping, shorting, intraday/options data, news sentiment, and income tax.
