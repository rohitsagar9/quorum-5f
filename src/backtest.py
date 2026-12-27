"""Daily event-driven backtest with shared step helper, t+1 open fills, ATR stops, and equity delivery costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.engine import Decision, decide_action, compute_composite
from src.factors import FACTOR_COLUMNS
from src.risk import (
    RiskManager,
    calculate_position_size,
    compute_buy_costs,
    compute_sell_costs,
)


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    decisions: pd.DataFrame
    risk_summary: dict[str, Any]
    entry_threshold: float
    exit_threshold: float


@dataclass
class PortfolioState:
    cash: float
    prev_close_equity: float
    shares: int = 0
    entry_date_str: str = ""
    entry_raw_open: float = 0.0
    entry_fill_price: float = 0.0
    entry_explicit_cost: float = 0.0
    entry_slippage_cost: float = 0.0
    entry_atr: float = 0.0
    entry_stop: float = 0.0
    entry_rule: str = ""
    entry_reason: str = ""
    hold_days: int = 0
    pending_order: str | None = None
    pending_rule: str = ""
    pending_reason: str = ""
    pending_atr: float = float("nan")
    trades: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.trades is None:
            self.trades = []


def _execute_sell(
    state: PortfolioState,
    date_str: str,
    raw_exec_price: float,
    exit_rule: str,
    risk_mgr: RiskManager,
    costs_cfg: dict[str, Any],
) -> None:
    """Execute a long exit at `raw_exec_price` with full statutory + slippage costs."""
    sell_costs = compute_sell_costs(state.shares, raw_exec_price, costs_cfg)
    exit_fill_price = raw_exec_price * (1.0 - float(costs_cfg["slippage_pct"]))
    proceeds = state.shares * exit_fill_price - sell_costs.explicit_total
    state.cash += proceeds

    raw_gross_pnl = (raw_exec_price - state.entry_raw_open) * state.shares
    explicit_costs = state.entry_explicit_cost + sell_costs.explicit_total
    slippage_costs = state.entry_slippage_cost + sell_costs.slippage
    net_pnl = (exit_fill_price - state.entry_fill_price) * state.shares - explicit_costs
    invested_basis = state.shares * state.entry_fill_price + state.entry_explicit_cost

    state.trades.append(
        {
            "entry_date": state.entry_date_str,
            "exit_date": date_str,
            "shares": state.shares,
            "entry_raw_open": state.entry_raw_open,
            "entry_price": state.entry_fill_price,
            "stop_price": state.entry_stop,
            "exit_raw_price": raw_exec_price,
            "exit_price": exit_fill_price,
            "raw_gross_pnl": raw_gross_pnl,
            "explicit_costs": explicit_costs,
            "slippage_costs": slippage_costs,
            "costs": explicit_costs + slippage_costs,
            "net_pnl": net_pnl,
            "return_pct": net_pnl / invested_basis if invested_basis > 0 else 0.0,
            "hold_days": max(1, state.hold_days),
            "entry_rule": state.entry_rule,
            "exit_rule": exit_rule,
            "entry_reason": state.entry_reason,
        }
    )
    state.shares = 0
    state.hold_days = 0
    risk_mgr.on_exit()


def _execute_buy(
    state: PortfolioState,
    date_str: str,
    day_open: float,
    pending_atr: float,
    risk_mgr: RiskManager,
    risk_cfg: dict[str, Any],
    costs_cfg: dict[str, Any],
) -> bool:
    """Execute a long entry at day open with ATR risk budget and 30% equity cap."""
    atr_for_size = pending_atr if not pd.isna(pending_atr) and pending_atr > 0 else 0.0
    qty = calculate_position_size(
        equity=state.prev_close_equity,
        cash=state.cash,
        entry_price_est=day_open,
        atr14=atr_for_size,
        risk_cfg=risk_cfg,
        costs_cfg=costs_cfg,
        half_size_mode=risk_mgr.half_size_mode,
    )
    if qty <= 0:
        return False

    buy_costs = compute_buy_costs(qty, day_open, costs_cfg)
    entry_fill_price = day_open * (1.0 + float(costs_cfg["slippage_pct"]))
    total_outflow = qty * entry_fill_price + buy_costs.explicit_total
    if total_outflow > state.cash + 1e-9:
        return False

    state.cash -= total_outflow
    state.shares = qty
    state.entry_date_str = date_str
    state.entry_raw_open = day_open
    state.entry_fill_price = entry_fill_price
    state.entry_explicit_cost = buy_costs.explicit_total
    state.entry_slippage_cost = buy_costs.slippage
    state.entry_atr = atr_for_size
    state.entry_stop = entry_fill_price - float(risk_cfg["stop_atr_mult"]) * atr_for_size
    state.entry_rule = state.pending_rule
    state.entry_reason = state.pending_reason
    state.hold_days = 0
    risk_mgr.on_entry(entry_fill_price, atr_for_size, float(risk_cfg["stop_atr_mult"]))
    return True


def step_portfolio_day(
    state: PortfolioState,
    risk_mgr: RiskManager,
    dt: pd.Timestamp,
    day_open: float,
    day_high: float,
    day_low: float,
    day_close: float,
    risk_cfg: dict[str, Any],
    costs_cfg: dict[str, Any],
    date_str: str | None = None,
) -> tuple[float, float, str | None, bool]:
    """Advance portfolio and RiskManager through one full trading day (shared with random benchmark)."""
    d_str = date_str or dt.strftime("%Y-%m-%d")
    risk_mgr.start_of_day(dt, state.prev_close_equity)

    exit_rule_today: str | None = None
    opened_today = False
    stopped_today = False

    if state.pending_order == "SELL" and state.shares > 0:
        _execute_sell(state, d_str, day_open, state.pending_rule, risk_mgr, costs_cfg)
        exit_rule_today = state.pending_rule
    elif state.pending_order == "BUY" and state.shares == 0:
        if not risk_mgr.entry_block_reason():
            opened_today = _execute_buy(
                state, d_str, day_open, state.pending_atr, risk_mgr, risk_cfg, costs_cfg
            )

    state.pending_order = None

    if state.shares > 0:
        state.hold_days += 1
        stop_trigger = risk_mgr.check_intraday_stop(day_open, day_low)
        if stop_trigger is not None:
            _execute_sell(state, d_str, stop_trigger, "ATR_STOP", risk_mgr, costs_cfg)
            exit_rule_today = "ATR_STOP"
            stopped_today = True

    position_value = state.shares * day_close
    close_equity = state.cash + position_value
    daily_return = (close_equity / state.prev_close_equity - 1.0) if state.prev_close_equity > 0 else 0.0

    eod_exit_rule, entry_block_reason = risk_mgr.end_of_day(dt, close_equity, state.shares > 0)
    if eod_exit_rule is not None and state.shares > 0 and not stopped_today:
        state.pending_order = "SELL"
        state.pending_rule = eod_exit_rule

    state.prev_close_equity = close_equity
    return close_equity, daily_return, entry_block_reason, opened_today


def _resolve_next_signal(
    state: PortfolioState,
    row_f: pd.Series,
    day_atr: float,
    comp: float,
    entry_threshold: float,
    exit_threshold: float,
    entry_block_reason: str | None,
) -> Decision:
    """Resolve overnight decision using day t factor scores after EOD risk controls."""
    scores = {c: float(row_f[c]) if not pd.isna(row_f[c]) else float("nan") for c in FACTOR_COLUMNS}
    dec = decide_action(
        scores=scores,
        composite=comp,
        in_position=state.shares > 0,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        entry_block_reason=entry_block_reason,
    )
    if state.pending_order is None:
        if dec.action == "BUY" and state.shares == 0:
            state.pending_order = "BUY"
            state.pending_rule = dec.rule
            state.pending_reason = dec.reason
            state.pending_atr = day_atr
        elif dec.action == "SELL" and state.shares > 0:
            state.pending_order = "SELL"
            state.pending_rule = dec.rule
            state.pending_reason = dec.reason
    elif state.shares > 0 and state.pending_order == "SELL":
        dec = Decision(
            action="SELL",
            composite=dec.composite,
            rule=state.pending_rule,
            reason=f"Forced exit scheduled for next open: {state.pending_rule}.",
        )
    return dec


def run_backtest(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    entry_threshold: float,
    exit_threshold: float,
    start_date: str | None = None,
    end_date: str | None = None,
    active_cols: list[str] | None = None,
) -> BacktestResult:
    """Run causal daily backtest over `[start_date, end_date]` with next-open fills."""
    rcfg = cfg["risk"]
    ccfg = cfg["costs"]

    composite = compute_composite(factors_df, active_cols=active_cols)
    idx = market_df.index
    if start_date:
        idx = idx[idx >= pd.Timestamp(start_date)]
    if end_date:
        idx = idx[idx <= pd.Timestamp(end_date)]

    mdf = market_df.loc[idx]
    fdf = factors_df.loc[idx]
    cdf = composite.loc[idx]

    init_cap = float(rcfg["initial_capital"])
    risk_mgr = RiskManager.from_config(rcfg)
    state = PortfolioState(cash=init_cap, prev_close_equity=init_cap)

    eq_rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []

    for i, dt in enumerate(mdf.index):
        row_m = mdf.iloc[i]
        row_f = fdf.iloc[i]
        day_close = float(row_m["close"])
        day_atr = float(row_f["atr14"])
        comp = float(cdf.iloc[i]) if not pd.isna(cdf.iloc[i]) else float("nan")

        close_equity, daily_return, entry_block_reason, _ = step_portfolio_day(
            state=state,
            risk_mgr=risk_mgr,
            dt=dt,
            day_open=float(row_m["open"]),
            day_high=float(row_m["high"]),
            day_low=float(row_m["low"]),
            day_close=day_close,
            risk_cfg=rcfg,
            costs_cfg=ccfg,
        )
        dec = _resolve_next_signal(
            state=state,
            row_f=row_f,
            day_atr=day_atr,
            comp=comp,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
            entry_block_reason=entry_block_reason,
        )

        planned_qty = (
            calculate_position_size(
                equity=close_equity,
                cash=state.cash,
                entry_price_est=day_close,
                atr14=day_atr,
                risk_cfg=rcfg,
                costs_cfg=ccfg,
                half_size_mode=risk_mgr.half_size_mode,
            )
            if dec.action == "BUY"
            else (state.shares if state.shares > 0 else 0)
        )
        planned_stop = (
            day_close - float(rcfg["stop_atr_mult"]) * day_atr
            if dec.action == "BUY" and not pd.isna(day_atr)
            else (risk_mgr.stop_price if state.shares > 0 else float("nan"))
        )

        dec_rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "action": dec.action,
                "rule": dec.rule,
                "composite": dec.composite,
                **{c: float(row_f[c]) if not pd.isna(row_f[c]) else float("nan") for c in FACTOR_COLUMNS},
                "close": day_close,
                "atr14": day_atr,
                "planned_qty": int(planned_qty),
                "planned_stop": float(planned_stop) if not pd.isna(planned_stop) else 0.0,
                "reason": dec.reason,
            }
        )
        eq_rows.append(
            {
                "date": dt,
                "close": day_close,
                "cash": state.cash,
                "shares": state.shares,
                "position_value": state.shares * day_close,
                "equity": close_equity,
                "daily_return": daily_return,
                "in_market": state.shares > 0,
                "half_size_mode": risk_mgr.half_size_mode,
                "paused": risk_mgr.pause_days_remaining > 0,
                "permanent_stop": risk_mgr.permanent_stop,
            }
        )

    eq_df = pd.DataFrame(eq_rows).set_index("date")
    trades_df = pd.DataFrame(state.trades)
    dec_df = pd.DataFrame(dec_rows)

    worst_pct = float(trades_df["return_pct"].min()) if not trades_df.empty else 0.0
    worst_inr = float(trades_df["net_pnl"].min()) if not trades_df.empty else 0.0
    risk_summary = {
        "pause_count": len(risk_mgr.pause_events),
        "pause_events": risk_mgr.pause_events,
        "permanent_stop_triggered": risk_mgr.permanent_stop,
        "permanent_stop_date": risk_mgr.permanent_stop_date,
        "worst_trade_pct": worst_pct,
        "worst_trade_inr": worst_inr,
    }
    return BacktestResult(
        equity_curve=eq_df,
        trades=trades_df,
        decisions=dec_df,
        risk_summary=risk_summary,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
    )
