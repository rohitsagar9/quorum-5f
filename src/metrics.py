"""Performance metrics (dividends excluded), 6% idle-cash line, and periodic tables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252.0


def compute_cagr(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0 or equity.iloc[-1] <= 0:
        return 0.0
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return 0.0
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def compute_max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    dd = equity / equity.cummax() - 1.0
    return float(dd.min())


def compute_sharpe(daily_returns: pd.Series, risk_free_rate: float = 0.06) -> float:
    if len(daily_returns) < 2:
        return 0.0
    daily_rf = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = daily_returns - daily_rf
    std = float(excess.std(ddof=1))
    if std <= 1e-12 or pd.isna(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def compute_equity_with_cash_yield(
    equity_curve: pd.DataFrame, cash_rate: float = 0.06
) -> pd.Series:
    """Recompute daily equity if idle cash earned `cash_rate` p.a. continuously."""
    daily_cash_r = (1.0 + cash_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    eq_cash = pd.Series(index=equity_curve.index, dtype=float)
    init_eq = float(equity_curve["equity"].iloc[0]) if not equity_curve.empty else 1_000_000.0
    running_eq = init_eq
    eq_cash.iloc[0] = running_eq

    for i in range(1, len(equity_curve)):
        prev_eq = float(equity_curve["equity"].iloc[i - 1])
        prev_cash = float(equity_curve["cash"].iloc[i - 1])
        strat_ret = float(equity_curve["daily_return"].iloc[i])
        cash_share = max(0.0, min(1.0, prev_cash / prev_eq)) if prev_eq > 0 else 1.0
        running_eq = running_eq * (1.0 + strat_ret + cash_share * daily_cash_r)
        eq_cash.iloc[i] = running_eq
    return eq_cash


def compute_periodic_returns(equity_curve: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute calendar annual and monthly return tables (dividends excluded)."""
    eq = equity_curve["equity"]
    annual_rows = []
    for year, grp in eq.groupby(eq.index.year):
        prev_end = eq.loc[eq.index < grp.index[0]]
        base = float(prev_end.iloc[-1]) if not prev_end.empty else float(grp.iloc[0])
        ret = float(grp.iloc[-1] / base - 1.0) if base > 0 else 0.0
        dd = float((grp / grp.cummax() - 1.0).min())
        annual_rows.append({"year": int(year), "return_pct": ret, "max_drawdown": dd})

    monthly_rows = []
    for (year, month), grp in eq.groupby([eq.index.year, eq.index.month]):
        prev_end = eq.loc[eq.index < grp.index[0]]
        base = float(prev_end.iloc[-1]) if not prev_end.empty else float(grp.iloc[0])
        ret = float(grp.iloc[-1] / base - 1.0) if base > 0 else 0.0
        monthly_rows.append({"year": int(year), "month": int(month), "return_pct": ret})

    return pd.DataFrame(annual_rows), pd.DataFrame(monthly_rows)


def summarize_performance(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    risk_summary: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute full headline metrics (price returns, dividends excluded)."""
    rf = float(cfg["evaluation"]["risk_free_rate"])
    cash_rate = float(cfg["evaluation"]["cash_return_rate"])
    monthly_target = float(cfg["risk"]["monthly_target_pct"])

    eq = equity_curve["equity"]
    rets = equity_curve["daily_return"].iloc[1:]
    eq_with_cash = compute_equity_with_cash_yield(equity_curve, cash_rate=cash_rate)
    rets_with_cash = eq_with_cash.pct_change().dropna()

    init_cap = float(cfg["risk"]["initial_capital"])
    final_eq = float(eq.iloc[-1])
    exposure = float(equity_curve["in_market"].mean()) if not equity_curve.empty else 0.0
    avg_cap_inv = float((equity_curve["position_value"] / equity_curve["equity"]).mean()) if not equity_curve.empty else 0.0
    cagr = compute_cagr(eq)

    _, monthly_df = compute_periodic_returns(equity_curve)
    months_hitting_target = (
        int((monthly_df["return_pct"] >= monthly_target).sum()) if not monthly_df.empty else 0
    )

    if trades.empty:
        trade_stats = {
            "trade_count": 0, "win_rate": 0.0,
            "avg_win_inr": 0.0, "avg_loss_inr": 0.0,
            "avg_win_pct": 0.0, "avg_loss_pct": 0.0, "avg_hold_days": 0.0,
            "raw_gross_pnl_inr": 0.0, "explicit_costs_inr": 0.0,
            "slippage_costs_inr": 0.0, "total_costs_inr": 0.0, "realized_net_pnl_inr": 0.0,
        }
    else:
        wins = trades[trades["net_pnl"] > 0]
        losses = trades[trades["net_pnl"] <= 0]
        trade_stats = {
            "trade_count": int(len(trades)),
            "win_rate": float((trades["net_pnl"] > 0).mean()),
            "avg_win_inr": float(wins["net_pnl"].mean()) if not wins.empty else 0.0,
            "avg_loss_inr": float(losses["net_pnl"].mean()) if not losses.empty else 0.0,
            "avg_win_pct": float(wins["return_pct"].mean()) if not wins.empty else 0.0,
            "avg_loss_pct": float(losses["return_pct"].mean()) if not losses.empty else 0.0,
            "avg_hold_days": float(trades["hold_days"].mean()),
            "raw_gross_pnl_inr": float(trades["raw_gross_pnl"].sum()),
            "explicit_costs_inr": float(trades["explicit_costs"].sum()),
            "slippage_costs_inr": float(trades["slippage_costs"].sum()),
            "total_costs_inr": float(trades["costs"].sum()),
            "realized_net_pnl_inr": float(trades["net_pnl"].sum()),
        }

    return {
        "start_date": equity_curve.index[0].strftime("%Y-%m-%d"),
        "end_date": equity_curve.index[-1].strftime("%Y-%m-%d"),
        "trading_days": int(len(equity_curve)),
        "initial_capital": init_cap,
        "final_equity": final_eq,
        "total_return": float(final_eq / init_cap - 1.0),
        "cagr": cagr,
        "max_drawdown": compute_max_drawdown(eq),
        "sharpe": compute_sharpe(rets, risk_free_rate=rf),
        "sharpe_rf0": compute_sharpe(rets, risk_free_rate=0.0),
        "risk_free_rate": rf,
        "exposure": exposure,
        "avg_capital_invested_pct": avg_cap_inv,
        "cagr_per_capital_invested": float(cagr / avg_cap_inv) if avg_cap_inv > 1e-6 else 0.0,
        "cash_rate": cash_rate,
        "final_equity_with_cash": float(eq_with_cash.iloc[-1]),
        "cagr_with_cash": compute_cagr(eq_with_cash),
        "sharpe_with_cash": compute_sharpe(rets_with_cash, risk_free_rate=rf),
        "max_drawdown_with_cash": compute_max_drawdown(eq_with_cash),
        **trade_stats,
        "months_hitting_target_count": months_hitting_target,
        "pause_count": int(risk_summary["pause_count"]),
        "permanent_stop_triggered": bool(risk_summary["permanent_stop_triggered"]),
        "worst_trade_pct": float(risk_summary["worst_trade_pct"]),
        "worst_trade_inr": float(risk_summary["worst_trade_inr"]),
    }
