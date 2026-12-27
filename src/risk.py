"""NSE equity delivery cost model, ATR position sizing (30% cap), and hard risk controls."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class TradeCosts:
    stt: float
    stamp_duty: float
    exchange_txn: float
    sebi_fee: float
    gst: float
    dp_charge: float
    explicit_total: float
    slippage: float
    total: float


def compute_buy_costs(shares: int, raw_open: float, costs_cfg: dict[str, Any]) -> TradeCosts:
    """Equity delivery buy costs: 0.1% STT + 0.015% stamp + NSE/SEBI + 18% GST + 0.05% slippage."""
    if shares <= 0:
        return TradeCosts(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fill_price = raw_open * (1.0 + float(costs_cfg["slippage_pct"]))
    turnover = shares * fill_price
    stt = turnover * float(costs_cfg["stt_buy_pct"])
    stamp = turnover * float(costs_cfg["stamp_duty_buy_pct"])
    exch = turnover * float(costs_cfg["exchange_charge_pct"])
    sebi = turnover * float(costs_cfg["sebi_fee_pct"])
    gst = (exch + sebi) * float(costs_cfg["gst_pct"])
    explicit = stt + stamp + exch + sebi + gst
    slippage = shares * raw_open * float(costs_cfg["slippage_pct"])
    return TradeCosts(stt, stamp, exch, sebi, gst, 0.0, explicit, slippage, explicit + slippage)


def compute_sell_costs(shares: int, raw_open: float, costs_cfg: dict[str, Any]) -> TradeCosts:
    """Equity delivery sell costs: 0.1% STT + NSE/SEBI + 18% GST + DP charge + 0.05% slippage."""
    if shares <= 0:
        return TradeCosts(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fill_price = raw_open * (1.0 - float(costs_cfg["slippage_pct"]))
    turnover = shares * fill_price
    stt = turnover * float(costs_cfg["stt_sell_pct"])
    exch = turnover * float(costs_cfg["exchange_charge_pct"])
    sebi = turnover * float(costs_cfg["sebi_fee_pct"])
    gst = (exch + sebi) * float(costs_cfg["gst_pct"])
    dp = float(costs_cfg["dp_charge_sell_inr"])
    explicit = stt + exch + sebi + gst + dp
    slippage = shares * raw_open * float(costs_cfg["slippage_pct"])
    return TradeCosts(stt, 0.0, exch, sebi, gst, dp, explicit, slippage, explicit + slippage)


def calculate_position_size(
    equity: float,
    cash: float,
    entry_price_est: float,
    atr14: float,
    risk_cfg: dict[str, Any],
    costs_cfg: dict[str, Any],
    half_size_mode: bool = False,
) -> int:
    """1% risk budget sizing over 2*ATR14 stop, capped at 30% of equity (15% half-size) and cash."""
    if (
        equity <= 0
        or cash <= 0
        or pd.isna(entry_price_est)
        or entry_price_est <= 0
        or pd.isna(atr14)
        or atr14 <= 0
    ):
        return 0

    stop_dist = float(risk_cfg["stop_atr_mult"]) * float(atr14)
    size_mult = 0.5 if half_size_mode else 1.0
    risk_budget = equity * float(risk_cfg["risk_per_trade_pct"]) * size_mult
    raw_qty = risk_budget / stop_dist

    max_pos_pct = float(risk_cfg["max_position_pct"]) * size_mult
    cap_qty = (equity * max_pos_pct) / entry_price_est

    fill_mult = 1.0 + float(costs_cfg["slippage_pct"])
    exch_sebi = float(costs_cfg["exchange_charge_pct"]) + float(costs_cfg["sebi_fee_pct"])
    fee_rate = (
        float(costs_cfg["stt_buy_pct"])
        + float(costs_cfg["stamp_duty_buy_pct"])
        + exch_sebi * (1.0 + float(costs_cfg["gst_pct"]))
    )
    max_cash_qty = cash / (entry_price_est * fill_mult * (1.0 + fee_rate))
    return max(0, math.floor(min(raw_qty, cap_qty, max_cash_qty)))


@dataclass
class RiskManager:
    """Enforces 8% drawdown pause + half-size recovery, 10% starting-capital stop, +1.5% monthly cap, and 20d hold."""

    initial_capital: float
    drawdown_pause_pct: float = 0.08
    drawdown_pause_days: int = 20
    overall_max_loss_pct: float = 0.10
    monthly_target_pct: float = 0.015
    max_hold_days: int = 20

    peak_equity: float = 0.0
    dd_reference_peak: float = 0.0
    pause_days_remaining: int = 0
    half_size_mode: bool = False
    permanent_stop: bool = False
    permanent_stop_date: str | None = None
    month_start_equity: float = 0.0
    current_month: tuple[int, int] | None = None
    monthly_target_hit: bool = False
    pause_events: list[dict[str, Any]] = field(default_factory=list)
    days_in_trade: int = 0
    entry_fill_price: float = 0.0
    stop_price: float = 0.0

    def __post_init__(self) -> None:
        self.peak_equity = self.initial_capital
        self.dd_reference_peak = self.initial_capital
        self.month_start_equity = self.initial_capital

    @classmethod
    def from_config(cls, risk_cfg: dict[str, Any]) -> RiskManager:
        return cls(
            initial_capital=float(risk_cfg["initial_capital"]),
            drawdown_pause_pct=float(risk_cfg["drawdown_pause_pct"]),
            drawdown_pause_days=int(risk_cfg["drawdown_pause_days"]),
            overall_max_loss_pct=float(risk_cfg["overall_max_loss_pct"]),
            monthly_target_pct=float(risk_cfg["monthly_target_pct"]),
            max_hold_days=int(risk_cfg["max_hold_days"]),
        )

    def start_of_day(self, dt: pd.Timestamp, prev_close_equity: float) -> None:
        ym = (dt.year, dt.month)
        if self.current_month != ym:
            self.current_month = ym
            self.month_start_equity = prev_close_equity
            self.monthly_target_hit = False

    def on_entry(self, entry_fill_price: float, atr14: float, stop_atr_mult: float) -> None:
        self.days_in_trade = 0
        self.entry_fill_price = entry_fill_price
        self.stop_price = entry_fill_price - stop_atr_mult * atr14

    def on_exit(self) -> None:
        self.days_in_trade = 0
        self.entry_fill_price = 0.0
        self.stop_price = 0.0

    def check_intraday_stop(self, day_open: float, day_low: float) -> float | None:
        """Stop triggers first at open on gap-down, else at stop level if low <= stop."""
        if self.stop_price <= 0:
            return None
        if day_open <= self.stop_price:
            return float(day_open)
        if day_low <= self.stop_price:
            return float(self.stop_price)
        return None

    def end_of_day(
        self, dt: pd.Timestamp, close_equity: float, in_position: bool
    ) -> tuple[str | None, str | None]:
        """Update equity peaks, drawdown pause, permanent stop, and monthly target."""
        if in_position:
            self.days_in_trade += 1

        if close_equity > self.peak_equity:
            self.peak_equity = close_equity
            self.half_size_mode = False
        self.dd_reference_peak = max(self.dd_reference_peak, close_equity)

        # Check monthly +1.5% profit cap on entries
        if (
            self.month_start_equity > 0
            and not self.monthly_target_hit
            and (close_equity / self.month_start_equity - 1.0) >= self.monthly_target_pct
        ):
            self.monthly_target_hit = True

        # Check 10% permanent stop measured from starting capital (highest priority)
        overall_dd = close_equity / self.initial_capital - 1.0
        if not self.permanent_stop and overall_dd <= -self.overall_max_loss_pct:
            self.permanent_stop = True
            self.permanent_stop_date = dt.strftime("%Y-%m-%d")
            return ("PERMANENT_STOP" if in_position else None), "Permanent 10% stop reached"

        # Check 8% drawdown pause from reference peak
        dd_ref = close_equity / self.dd_reference_peak - 1.0
        if self.pause_days_remaining == 0 and dd_ref <= -self.drawdown_pause_pct:
            self.pause_days_remaining = self.drawdown_pause_days
            self.half_size_mode = True
            self.pause_events.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "equity": round(close_equity, 2),
                    "peak_equity": round(self.peak_equity, 2),
                    "dd_from_peak": round(close_equity / self.peak_equity - 1.0, 4),
                    "dd_from_ref": round(dd_ref, 4),
                }
            )
            return ("DRAWDOWN_PAUSE_EXIT" if in_position else None), "8% drawdown pause triggered"

        if in_position and self.days_in_trade >= self.max_hold_days:
            return "TIME_EXIT_20D", f"Held for {self.days_in_trade} trading days"

        if self.pause_days_remaining > 0:
            self.pause_days_remaining -= 1
            if self.pause_days_remaining == 0:
                self.dd_reference_peak = close_equity

        return None, self.entry_block_reason()

    def entry_block_reason(self) -> str | None:
        if self.permanent_stop:
            return f"permanent 10% stop triggered on {self.permanent_stop_date}"
        if self.pause_days_remaining > 0:
            return f"drawdown pause ({self.pause_days_remaining}d remaining)"
        if self.monthly_target_hit:
            return "+1.5% monthly target reached"
        return None
