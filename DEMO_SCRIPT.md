# 3-Minute Demo Script & Live-Call Practice Guide

## Opening Pitch (0:00 – 0:25)
> "I built a causal 5-factor trading decision system for **RELIANCE.NS**—selected ex-ante as India's largest listed company at end-2021—using official NSE delivery data, verified equity delivery tax rules, strict risk limits, and a one-command offline reproduction pipeline (`python run.py`)."

## Demo Flow (Run `python -m streamlit run app.py`)
1. **0:25 – 1:00 | Today's Decision Screen (`Today` tab)**
   - Point directly at the one-screen readout on `2026-12-24`: **Action (`STAY OUT`)**, **Composite (`-0.231`)**, **Stop**, **Quantity (`0 sh`)**, and the plain-English reason string naming the exact drivers (`Relative Strength -0.70`, `Delivery Conviction -0.42`).
   - Show the threshold gauge and all five `[-1, +1]` factor bars.
2. **1:00 – 1:45 | Own Factor Story (`Factors (F5 Story)` tab)**
   - Explain what NSE delivery percentage measures (shares settled in demat vs intraday trading) and why spiking delivery aligned with return sign signals conviction (`F5`).
   - Show honesty: report that standalone `2012–2021` factor tests were weak (didn't flip signs per Gate 3!), `F5` helped Validation strongly (`-1.16` ΔSharpe when dropped), and hurt slightly in Holdout (`+0.20`), where `F1` (`-1.40`) and `F2` (`-1.68`) drove Holdout resilience.
3. **1:45 – 2:25 | Risk Rules Firing on Real Dates (`Risk & Stress` tab)**
   - Show the **real `8%` drawdown pause dates**: `2015-12-04` (Train, `-8.04%` DD) and `2026-12-03` (Holdout, `-8.05%` DD) where the system exited and switched to 20-day cooldown + half-size mode (`15%` cap).
   - Point out that `30%` max position cap + `2×ATR14` stops kept the **worst single trade across 15 years to `-5.88%`** (`-₹10,940`), and never hit the `10%` starting-capital permanent stop.
4. **2:25 – 3:00 | Backtest & Honest Takeaways (`Performance` tab)**
   - Show `2024–2026` Unseen Holdout: **`-1.33%` CAGR (`+4.02%` with 6% idle cash), `-8.09%` Max DD**, beating `100%` Buy & Hold (`-1.75%` CAGR, `-27.64%` Max DD) and ranking **`71.6%`ile CAGR / `77.0%`ile Sharpe** among 1,000 full-rule random entries.
   - Close with why total 15-year net was slightly flat (`-₹2,732`) despite `+₹86,199` gross profit: single-stock equity delivery costs (`₹88,930`, led by `0.1%` buy+sell STT).

---

## 5 Live-Call Changes to Rehearse Without AI
1. **Tighten or loosen the BUY threshold:** In `config.yaml`, change `engine.entry_threshold` (`0.1587` → `0.20`). Show `decide_action()` in `src/engine.py`.
2. **Widen ATR stop (`2×` → `3×`):** In `config.yaml`, change `risk.stop_atr_mult` (`2.0` → `3.0`). Show `calculate_position_size()` and `RiskManager.on_entry()` in `src/risk.py`.
3. **Change the 30% position cap (`0.30` → `0.25`):** In `config.yaml`, change `risk.max_position_pct`.
4. **Block entries when VIX exceeds 25:** In `src/backtest.py` inside `run_backtest`, check `if float(row_m["vix_close"]) > 25.0 and not entry_block_reason: entry_block_reason = "VIX > 25"` before `_resolve_next_signal(...)`.
5. **Re-run tests immediately after any change:** Run `python -m pytest tests/test_risk.py tests/test_factors.py tests/test_backtest.py -v`.
