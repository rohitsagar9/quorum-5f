# 5-Factor Trading Decision System (RELIANCE.NS)

A transparent, causal, daily 5-factor trading system and backtest for `RELIANCE.NS` (selected ex-ante as India's most valuable listed company at end-2021), built with verified NSE Bhavcopy + NSE Delivery Conviction (`MTO` / `sec_bhavdata_full`) data, single-stock equity delivery tax rules, strict train/validation/holdout separation, and a Streamlit dashboard.

## Quickstart (Fresh Clone — Offline Reproducible)

All verified input CSVs (`data/*.csv` through `2026-12-24`; `end_date: "2026-12-25"` because `yfinance` `end` is exclusive) are committed in `data/`, so a fresh clone reproduces every result offline:

```bash
pip install -r requirements.txt
python run.py
python -m pytest -v
python -m streamlit run app.py
```

## Project Layout

```text
config.yaml               Frozen parameters, calibrated thresholds, 30% position cap, and NSE equity delivery costs
NEW_PROJECT.md            Pre-specified design, data gates, factor definitions, and acceptance gates
data/                     Committed input CSVs (RELIANCE, NSEI, India VIX, NSE delivery history, Phase 0 audit report)
src/
  data.py                 Downloads/validates OHLCV, NSE index backfills, corporate-action audit, and NSE delivery %
  factors.py              Five causal factors in [-1, +1] (F1–F4 + own Factor F5: Delivery Conviction) and ATR14
  engine.py               Equal-weight composite, 70th/50th training thresholds, BUY/SELL/HOLD/STAY OUT + plain-English reason
  risk.py                 1% ATR risk sizing (30% equity cap), NSE delivery costs (0.1% STT buy & sell), 8% pause, 10% perm stop
  backtest.py             Shared `step_portfolio_day` helper (identical rules across system & random benchmark)
  metrics.py              CAGR, Sharpe (rf=0%/6%), drawdown, 6% idle-cash yield, capital-invested exposure (dividends excluded)
  evaluate.py             Training factor tests, 1,000 full-rule random runs, ablation, bootstrap, cost stress tests
tests/                    41 tests covering metrics, invariants, Phase 0 data, F5 formula, truncation, costs, risk, and Streamlit UI
app.py                    Streamlit storytelling dashboard (Today, Explain a day, Performance, Trades, Costs, Factors, Risk, What-if)
REPORT.md                 Backtest report with factor scorecard, yearly table, target audit, and equity/drawdown charts (dividends excluded)
assets/                   High-DPI equity and drawdown charts generated directly from outputs/
ONE_PAGE.md               Concise <=450-word submission summary (design, results, limits, excluded items, AI log)
DEMO_SCRIPT.md            3-minute demo script and live-call code tweak guide
```

## Live-Call Edit Guide

- **Change BUY/EXIT threshold:** edit `engine.entry_threshold` / `engine.exit_threshold` in `config.yaml`.
- **Change ATR stop or 30% cap:** edit `risk.stop_atr_mult` or `risk.max_position_pct` in `config.yaml`.
- **Modify equity delivery costs:** edit `costs` in `config.yaml` (used directly by `src/risk.py`).
- **Swap or tune a factor:** edit one pure function in `src/factors.py` (`FACTOR_COLUMNS`).
