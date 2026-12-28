# Quorum — Causal 5-Factor Trading Decision System (`RELIANCE.NS`)

[![Live App](https://img.shields.io/badge/Streamlit_Live-quorum--5f.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://quorum-5f.streamlit.app/)
[![CI](https://github.com/rohitsagar9/quorum-5f/actions/workflows/tests.yml/badge.svg)](https://github.com/rohitsagar9/quorum-5f/actions/workflows/tests.yml)
![Tests](https://img.shields.io/badge/pytest-46%20passed-2ea44f?style=flat-square)
![Lint](https://img.shields.io/badge/ruff-clean-6C72FF?style=flat-square)
![Frozen Tag](https://img.shields.io/badge/frozen_holdout-ad525e8-0f172a?style=flat-square)

**Live Dashboard:** [https://quorum-5f.streamlit.app/](https://quorum-5f.streamlit.app/)

> **Five factors, one explained decision.** Quorum scores `RELIANCE.NS` daily after market close using five causal factors bounded in `[-1, +1]`, generates an auditable order (`BUY`, `SELL`, `HOLD`, or `STAY OUT`) for the next session's open (`t+1`), enforces hard capital-preservation rules, and reproduces offline from one command.

---

## About & Core Principles

- **Ex-Ante Asset Selection:** `RELIANCE.NS` was selected upfront as India's largest listed company by market capitalization at the end of 2021 — never switched after observing returns.
- **Unbiased Holdout Discipline:** Training (`2012–2021`), validation (`2022–2023`), and holdout (`2024–2026`) boundaries were locked before unseen testing. Strategy rules, factor definitions, percentile thresholds, and risk parameters were frozen at tag **`ad525e8`** prior to running holdout once.
- **Dividends Excluded:** Both the strategy and all Buy & Hold / SMA200 benchmarks are evaluated strictly on price returns (no dividend reinvestment).
- **Verified Indian Equity Delivery Costs:** Realistic friction (`0.1%` STT on **both** buy and sell, `0.015%` buy stamp duty, NSE transaction + SEBI fees + 18% GST, `₹16` DP charge per sell, and `0.05%` per-side slippage) calibrated in `config.yaml`.
- **Honest Reporting:** Every negative result — weak training factor correlation, `F5` helping only in validation, scaled Buy & Hold outperformance, and two-sided STT friction — is disclosed alongside the safeguards.

---

## Interactive Dashboard (`https://quorum-5f.streamlit.app/`)

Built as a single-page dark interface (`app.py`) with 4 top KPI sparkline cards, a live next-open decision pill (`STAY OUT` on `2026-12-24`, composite `-0.231` vs. `+0.159` entry threshold), and 6 focused views:

| Tab | What It Shows |
|---|---|
| **Market** | Multi-horizon OHLC candlesticks (`6M`–`Full`), causal `SMA100`, executed `t+1` entry/exit markers, NSE cash volume, and official NSE delivery `%` vs. 20-day mean with bottom range slider. |
| **Decision** | Date replay picker (`2012–2026`) with `Previous day` / `Next day` controls, threshold dial/bars, 5-factor radar fingerprint, and logged plain-English rationale. |
| **Factors** | Interactive factor selector (`F1`–`F5`) displaying config formula, intuition, `2012–2026` score history, 3-period leave-one-out impact chart/table, plus `"Why not other factors"` (9 omitted indicators labelled **design choices, not tested**). |
| **Backtest** | Equity and underwater drawdown curves alongside **both** `100%` Buy & Hold and capital-scaled Buy & Hold, `Jan–Dec` + `Annual` return heatmap, calendar year table, formatted trade ledger, and CSV download. |
| **Risk** | Live audit of every `config.yaml` limit (`Target`, `Actual`, `Status`), exact rule-firing dates (`2015-12-04`, `2026-12-03`), and `1× / 2× / 3×` slippage stress tests. |
| **Lab** | In-memory exploratory `st.form` sensitivity runner (`Position cap` and `ATR stop multiple`) against the official frozen baseline — writes zero files. |

---

## Performance Summary (Frozen `ad525e8`, Price Returns Only)

| Period | Final Equity (`0%` cash) | CAGR (`0%` / `6%` cash) | Sharpe (`rf=0%` / `6%`) | Max DD | Avg Capital | Trades (`Win%`) | Raw Gross PnL | Total Costs | Net PnL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (`2012–2021`)** | `₹10,39,369` | `+0.39%` / `+5.96%` | `+0.18` / `-2.24` | `-9.99%` | `5.2%` | `131` (`42.7%`) | `+₹1,02,390` | `₹63,021` | `+₹39,369` |
| **Validation (`2022–2023`)** | `₹9,72,341` | `-1.40%` / `+3.94%` | `-0.45` / `-2.36` | `-6.65%` | `7.9%` | `25` (`52.0%`) | `-₹7,258` | `₹20,401` | `-₹27,659` |
| **Holdout (`2024–2026`, Unseen)** | **`₹9,60,910`** | **`-1.33%`** / `+4.02%` | `-0.43` / `-2.35` | **`-8.09%`** | `7.5%` | `30` (`50.0%`) | `-₹12,144` | `₹26,946` | `-₹39,090` |
| **Full (`2012–2026`)** | `₹9,97,268` | `-0.02%` / `+5.56%` | `+0.00` / `-2.69` | `-9.99%` | `4.8%` | `189` (`44.4%`) | `+₹86,199` | `₹88,930` | `-₹2,732` |

### Key Takeaways & Benchmarks (`Holdout 2024–2026`)
- **Both Buy & Hold Scales:** Quorum (`-1.33%` CAGR, `-8.09%` Max DD) outperformed **`100%` Buy & Hold** (`-1.75%` CAGR, `-27.64%` Max DD), but trailed **`7.5%` capital-scaled Buy & Hold** (`+0.04%` CAGR, `-2.29%` Max DD) because scaled Buy & Hold trades far less and incurs minimal transaction cost.
- **Random-Entry Null Baseline (`1,000` runs):** Ranked **`71.6th` percentile CAGR** and **`77.0th` percentile Sharpe** (caveat: random runs averaged `59.6` trades vs. the system's `30`, doubling turnover friction).
- **15-Year Reality:** Across `2012–2026`, Quorum generated `+₹86,199` gross profit before costs (`-₹12,144` pre-cost loss in Holdout), consumed by `₹88,930` of statutory equity delivery charges and slippage (`-₹2,732` net).

![Equity Curves — System vs 100% Buy & Hold vs Capital-Scaled Buy & Hold](assets/equity_curves.png)
![Drawdown Curves — System vs 100% Buy & Hold vs Capital-Scaled Buy & Hold](assets/drawdown_curves.png)

---

## Five Causal Factors (`[-1, +1]`)

Composite score = equal-weight mean of `F1`–`F5`. Frozen `2012–2021` `70th / 50th` percentile thresholds: **`+0.158725`** entry, **`+0.020474`** exit.

| Factor | Formula (`config.yaml` params) | Hypothesis | Helped In (`ablation.csv`) |
|---|---|---|---|
| **F1 · Relative Strength** | `clip(z_252(ret_63(RELIANCE) − ret_63(NIFTY)) / 2)` | Relative index leaders sustain medium-term sponsorship. | **2 / 3** (`Train`, `Holdout`) |
| **F2 · Trend** | `clip((close − SMA_100) / (5 × ATR_14))` | Volatility-scaled distance above `SMA100` captures trend strength. | **3 / 3** (`Train`, `Validation`, `Holdout`) |
| **F3 · Pullback** | `clip((50 − RSI_5) / 30)` *(zeroed if `> 0` & `close < SMA_100`)* | Short-term dips recover cleanly only inside broader uptrends. | **2 / 3** (`Validation`, `Holdout`) |
| **F4 · Market Fear** | `clip(1 − 2 × pct_252(India VIX))` | Calm volatility regimes carry lower equity tail risk. | **2 / 3** (`Train`, `Holdout`) |
| **F5 · Delivery Conviction *(Own)*** | `clip(((deliv%_t − mean_20_prev) / std_20_prev) × sign(ret_t) / 2)` | Elevated NSE delivery `%` aligned with return sign separates real share transfer from intraday churn. | **1 / 3** (`Validation +1.72pp`, hurt `Train`/`Holdout`) |

---

## Risk Management & Execution Rules

- **Sizing & Position Cap:** `1%` planned risk divided by `2 × ATR14` stop distance, capped at **`30%` of equity** (never breached across `189` trades).
- **Hard Stops & Exits:** Intraday `entry − 2 × ATR14` stop (gaps filled at open), `20`-day max holding limit (`max = 20` verified), and monthly `+1.5%` profit cap on new entries. *(Net realized losses reached `-1.08%` of entry equity on `8/189` full trades due to delivery costs added onto the `1%` pre-cost stop budget.)*
- **Drawdown Controls:**
  - **`8%` Drawdown Pause (`20` days + half-size `15%` cap):** Fired once in the 15-year run (`2015-12-04`, `-8.04%`) and once in the standalone Holdout run (`2026-12-03`, `-8.05%`).
  - **`10%` Starting-Capital Permanent Stop:** Never triggered (`-9.99%` lowest trough vs. `₹10,00,000` start).

---

## Quickstart (Fresh Clone — Offline Reproducible)

All Phase 0 audited datasets (`data/*.csv` covering `2011-01-03` to `2026-12-24`; `3,938` trading sessions, zero flat bars, zero zero-volume bars, zero missing values from `2012-01-02`, verified against NSE Bhavcopy for the 2017 bonus, 2020 rights issue, 2023 Jio Financial demerger, and 2024 bonus) are committed so any clone reproduces results offline:

```bash
pip install -r requirements.txt
python run.py              # Rebuilds outputs/* end-to-end (~70s)
python -m pytest -v        # Runs all 46 unit, invariant, data, cost, and UI tests
ruff check .               # Lint verification
streamlit run app.py       # Launches the Quorum dashboard locally
```

---

## Repository Structure

```text
config.yaml               Frozen parameters, calibrated thresholds, 30% cap, NSE delivery costs
NEW_PROJECT.md            Pre-specified rules, Phase 0 gates, factor definitions, acceptance criteria
data/                     Committed input CSVs (RELIANCE, NSEI, India VIX, NSE delivery %, Phase 0 JSON)
outputs/                  Precomputed CSV/JSON backtest artifacts power-loaded by the live Streamlit app
assets/                   High-resolution equity & drawdown comparison plots
src/
  data.py                 Yahoo/NSE ingestion, 35 NSE index backfills, holiday cleanup, corporate-action audit
  factors.py              Causal F1–F5 & ATR14 computations bounded strictly in [-1, +1]
  engine.py               Equal-weight composite, 70th/50th threshold calibration, plain-English decision text
  risk.py                 1% ATR sizing (30% cap), NSE equity delivery fee ledger, 8% pause, 10% permanent stop
  backtest.py             Shared `step_portfolio_day` simulation loop (identical across system & random runs)
  metrics.py              CAGR, Sharpe (rf=0%/6%), drawdown, 6% idle cash yield, capital-invested exposure
  evaluate.py             Training factor tests, 1,000 random-entry runs, ablation, block bootstrap, stress tests
tests/                    46 tests covering data integrity, F5 formula, no-lookahead truncation, invariants, metrics & UI
app.py                    Single-page dark Quorum Streamlit dashboard (Market, Decision, Factors, Backtest, Risk, Lab)
REPORT.md                 Full backtest audit report with factor scorecard, yearly breakdown, and target audit
ONE_PAGE.md               Concise <=450-word executive summary
AI_LOG.md                 Gate 4 decision record, caught bugs log, and rejected post-holdout ideas
DEMO_SCRIPT.md            Short demo guide & live-call rehearsal checklist
```

---

## Live-Call Edit Guide

- **Adjust entry / exit thresholds:** `engine.entry_threshold` / `engine.exit_threshold` in `config.yaml` (`decide_action()` in `src/engine.py`).
- **Change ATR stop or 30% position cap:** `risk.stop_atr_mult` / `risk.max_position_pct` in `config.yaml` (`src/risk.py`).
- **Update equity delivery taxes:** `costs` block in `config.yaml`.
- **Modify a factor:** edit one pure function in `src/factors.py` (`FACTOR_COLUMNS`).
