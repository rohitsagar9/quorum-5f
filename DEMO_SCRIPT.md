# 3-Minute Demo Script & Live-Call Practice Guide

## Opening Pitch (0:00 – 0:25)
> "I built a causal 5-factor trading decision system for **RELIANCE.NS**—selected ex-ante as India's largest listed company at end-2021—using official NSE delivery data, verified equity delivery tax rules, strict risk limits, and a one-command offline reproduction pipeline (`python run.py`)."

## Demo Flow (Run `python -m streamlit run app.py`)
1. **0:25 – 1:05 | Decision Engine (`Today` & `Explain a day` tabs)**
   - Show the single-screen decision view on `2026-12-24`: **Action (`STAY OUT`)**, **Composite (`-0.231`)**, **Stop**, **Quantity (`0 sh`)**, the five `[-1, +1]` factor bars, and plain-English reason naming exact drivers (`Relative Strength -0.70`, `Delivery Conviction -0.42`).
   - Open **`Explain a day`** and pick a date to show how every daily signal is auditable from saved decisions.
2. **1:05 – 1:50 | Own Factor & Honest Scorecard (`Factors` section)**
   - Explain what NSE delivery percentage measures (shares settled into demat accounts vs intraday churn) and why spiking delivery aligned with return direction signals conviction (`F5`).
   - Show the honest ablation scorecard: **Trend helped in `3/3` periods**, Relative Strength/Fear/Pullback helped in `2/3`, while **`F5 Delivery Conviction` helped ONLY in Validation (`+1.72pp` CAGR, `+1.16` Sharpe)** and hurt slightly in Train (`-0.08pp`) and Holdout (`-0.42pp`). Report that training composite correlation was `-0.10` (`2/10` positive years) and we rejected searching for a replacement factor after seeing Holdout.
3. **1:50 – 2:25 | Risk Rules Firing on Real Dates (`Risk & Targets` section)**
   - Show the real **`8%` drawdown pause dates**: `2015-12-04` (`-8.04%` DD) and `2026-12-03` (`-8.05%` DD).
   - Point out that `30%` max position cap + `2×ATR14` stops held worst trade across 15 years to `-₹10,940` (`-1.08%` equity at entry max net after equity costs vs `1%` pre-cost stop budget) and never hit the `10%` starting-capital stop.
4. **2:25 – 3:00 | Honest Results & Cost Breakdown (`Performance` & `Costs` sections)**
   - State **both** Holdout Buy & Hold comparisons honestly: system (`-1.33%` CAGR, `-8.09%` Max DD, `+4.02%` with 6% cash) beat **`100%` Buy & Hold (`-1.75%` CAGR, `-27.64%` Max DD)**, **but lost to `7.5%` capital-scaled Buy & Hold (`+0.04%` CAGR, `-2.29%` Max DD)**. Note that random-entry runs averaged `59.6` trades vs the system's `30`.
   - Show **`Costs`**: 15-year raw gross PnL was **`+₹86,199`**, absorbed by **`₹88,930` equity delivery charges** (`0.1%` buy+sell STT). Briefly show exploratory **`What-if`** sliders (read-only, writes zero files).

---

## 5 Live-Call Changes to Rehearse Without AI
1. **Tighten or loosen BUY threshold:** Edit `engine.entry_threshold` in `config.yaml` (`decide_action()` in `src/engine.py`).
2. **Widen ATR stop (`2×` → `3×`):** Edit `risk.stop_atr_mult` in `config.yaml` (`calculate_position_size()` / `RiskManager.on_entry()` in `src/risk.py`).
3. **Change 30% position cap (`0.30` → `0.25`):** Edit `risk.max_position_pct` in `config.yaml`.
4. **Block entries above VIX 25:** Add `if float(row_m["vix_close"]) > 25.0 and not entry_block_reason: entry_block_reason = "VIX > 25"` before `_resolve_next_signal(...)` in `src/backtest.py`.
5. **Re-run verification:** Run `python -m pytest -q` and `python -m ruff check .`.
