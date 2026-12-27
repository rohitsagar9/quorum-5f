# New project: 5-factor system on RELIANCE.NS

## Rules
1. Create a **new repo**. Don't change or delete `quorum`; it is the backup submission.
2. Stock: RELIANCE.NS, chosen as India's most valuable listed company at end-2021. Don't switch after seeing results.
3. Long-only, daily bars from 2012, fill at next open, capital ₹10,00,000, no leverage.
4. Train 2012-2021, validation 2022-2023, holdout 2024 onward. Commit and tag `frozen` before the holdout, then run it once.
5. Reuse quorum's engine, risk, metrics, tests and dashboard. Copy the code, not its results or thresholds.
6. Disclose in AI_LOG.md that an earlier Nifty ETF system was built first, so the 2024-2026 market was not wholly unfamiliar.

## Phase 0: data (stop if a gate fails)
- Check split, bonus, rights, and demerger adjustments against NSE bhavcopy, including the 2017 bonus, 2020 Reliance rights issue, 2023 Jio Financial demerger, and 2024 bonus issue.
- Fail on flat bars, zero volume, duplicate dates and unexplained moves over 15%.
- Check that NSE delivery-percentage history downloads from 2012 (plus 2011 warmup). Never fill in missing data.
- State that dividends are excluded from strategy and benchmark returns.
- Commit the input CSVs.

## Factors (each clipped to [-1, +1], written down before testing)
| # | Factor | Formula | Hypothesis |
|---|---|---|---|
| 1 | Relative strength | trailing 252-day z-score of (63-day stock return - 63-day Nifty return) / 2 | Leaders tend to keep leading |
| 2 | Trend | (close - SMA100) / (5 × ATR14) | Trends persist |
| 3 | Pullback | (50 - RSI5) / 30, no positive score below SMA100 | Dips recover in uptrends |
| 4 | Market fear | 1 - 2 × 252-day percentile of India VIX | High fear means more risk |
| 5 | **Delivery conviction** (own) | ((today's delivery % - mean of previous 20 days) / std of previous 20 days) × sign(day's return) / 2 | High delivery suggests buyers or sellers who intend to hold |

Fallback for factor 5, only if delivery data fails Phase 0: tug-of-war (10-day intraday minus overnight returns).

## Decision and risk
- Composite = equal-weight mean. Entry = 70th and exit = 50th percentile of training scores.
- Stop = entry - 2 × ATR14, with gaps filled at the open. Planned risk 1% per trade.
- **Position cap 30%** of equity.
- 8% drawdown pause, 10% permanent stop from starting capital, +1.5% monthly target, 20-day time exit.

## Costs
Single-stock delivery costs, not ETF costs: STT 0.1% on **both** buy and sell, stamp duty on buys, exchange and SEBI fees with GST, DP charge on sells, 0.05% slippage per side. Verify current rates.

## Gates
1. Data checks pass.
2. No-lookahead truncation test and a hand-calculated trade test pass.
3. Factor tests on training data only. Report weak factors; don't flip signs.
4. Before the holdout, record in the log whether this project or quorum will be submitted. Base it on data quality and whether I can explain the code, not on returns.
5. Fresh clone runs with `python run.py` and `python -m pytest`.

## Deliverables
README, backtest report (profit by period, win rate, drawdown, targets, buy-and-hold scaled by avg capital invested, full-rule random entries, leave-one-factor-out ablation; dividends excluded), ONE_PAGE.md (450 words max), AI_LOG.md, Streamlit dashboard (clear 1-screen decision view, delivery factor story, real risk-rule date example), GitHub Actions pytest CI, 3-minute demo script.
