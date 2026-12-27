"""Streamlit + Plotly dashboard for the RELIANCE.NS 5-Factor Trading Decision System."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

OUTPUTS_DIR = Path("outputs")
FACTOR_LABELS = {
    "f1_rel_strength": "F1: Relative Strength (63d vs Nifty)",
    "f2_trend": "F2: Trend (Close vs SMA100 / ATR14)",
    "f3_pullback": "F3: Pullback (RSI5 in Uptrends)",
    "f4_fear": "F4: Market Fear (India VIX)",
    "f5_delivery": "F5: Delivery Conviction (Own Factor)",
}


class MissingOutputsError(FileNotFoundError):
    """Raised when backtest output artifacts are not generated yet."""


def load_json_output(rel_path: str) -> dict[str, Any]:
    path = OUTPUTS_DIR / rel_path
    if not path.exists():
        raise MissingOutputsError(f"Missing output file '{path}'. Run `python run.py` first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_output(rel_path: str, parse_dates: list[str] | None = None) -> pd.DataFrame:
    path = OUTPUTS_DIR / rel_path
    if not path.exists():
        raise MissingOutputsError(f"Missing output file '{path}'. Run `python run.py` first.")
    return pd.read_csv(path, parse_dates=parse_dates)


def render_today_page() -> None:
    """Single readable decision screen: Action, 5 scores, Reason, Stop, Quantity."""
    st.header("Today's Decision Screen — RELIANCE.NS")
    latest = load_json_output("latest_decision.json")
    action = latest["action"]
    color_map = {"BUY": "#16a34a", "SELL": "#dc2626", "HOLD": "#2563eb", "STAY OUT": "#64748b"}
    badge_color = color_map.get(action, "#475569")

    c1, c2, c3, c4, c5 = st.columns([1.4, 1, 1, 1, 1])
    c1.markdown(
        f"<div style='padding:12px;border-radius:8px;background:{badge_color};color:white;text-align:center;'>"
        f"<div style='font-size:12px;opacity:0.9;'>ACTION ({latest['date']})</div>"
        f"<div style='font-size:28px;font-weight:700;'>{action}</div></div>",
        unsafe_allow_html=True,
    )
    c2.metric("Composite Score", f"{latest['composite']:+.3f}")
    c3.metric("Last Close", f"₹{latest['close']:.2f}")
    stop_txt = f"₹{latest['planned_stop']:.2f}" if float(latest["planned_stop"]) > 0 else "—"
    c4.metric("Stop (2×ATR14)", stop_txt)
    c5.metric("Quantity", f"{int(latest['planned_qty']):,} sh")

    st.info(f"**Decision Rule (`{latest['rule']}`):** {latest['reason']}")

    entry_thr = float(latest["entry_threshold"])
    exit_thr = float(latest["exit_threshold"])
    comp = float(latest["composite"])

    col_l, col_r = st.columns([1, 1.3])
    with col_l:
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=comp,
                number={"valueformat": "+.3f"},
                title={"text": f"Composite vs Thresholds (Exit {exit_thr:+.3f} | Entry {entry_thr:+.3f})"},
                gauge={
                    "axis": {"range": [-1, 1]},
                    "bar": {"color": badge_color},
                    "steps": [
                        {"range": [-1, exit_thr], "color": "#fee2e2"},
                        {"range": [exit_thr, entry_thr], "color": "#f1f5f9"},
                        {"range": [entry_thr, 1], "color": "#dcfce7"},
                    ],
                    "threshold": {"line": {"color": "#111827", "width": 3}, "thickness": 0.8, "value": entry_thr},
                },
            )
        )
        fig_g.update_layout(height=300, margin={"t": 55, "b": 10, "l": 25, "r": 25})
        st.plotly_chart(fig_g, width="stretch")

    with col_r:
        scores_df = pd.DataFrame(
            [{"Factor": label, "Score": float(latest[col])} for col, label in FACTOR_LABELS.items()]
        )
        fig_b = px.bar(
            scores_df,
            x="Score",
            y="Factor",
            orientation="h",
            range_x=[-1, 1],
            color="Score",
            color_continuous_scale=["#dc2626", "#cbd5e1", "#16a34a"],
            color_continuous_midpoint=0.0,
            text=scores_df["Score"].map(lambda v: f"{v:+.3f}"),
            title="Five Causal Factor Scores (Bounded in [-1, +1])",
        )
        fig_b.update_layout(height=300, coloraxis_showscale=False)
        st.plotly_chart(fig_b, width="stretch")


def render_performance_page() -> None:
    st.header("Backtest Performance (Dividends Excluded)")
    period_map = {
        "Holdout (2024–2026, Unseen Single Test)": "holdout",
        "Validation (2022–2023)": "validation",
        "Training (2012–2021)": "train",
        "Continuous Full History (2012–2026)": "full",
    }
    label = st.selectbox("Select Period", list(period_map.keys()), index=0)
    pkey = period_map[label]

    payload = load_json_output(f"{pkey}/summary.json")
    s = payload["summary"]
    b = payload["benchmarks"]
    boot = payload.get("bootstrap", {})

    eq_df = load_csv_output(f"{pkey}/equity_curve.csv", parse_dates=["date"]).set_index("date")
    annual_df = load_csv_output(f"{pkey}/annual_returns.csv")
    monthly_df = load_csv_output(f"{pkey}/monthly_returns.csv")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Final Equity (0% cash)", f"₹{s['final_equity']:,.0f}", f"{s['total_return']:.2%}")
    c2.metric("CAGR (0% / 6% cash)", f"{s['cagr']:.2%} / {s['cagr_with_cash']:.2%}")
    c3.metric("Sharpe (rf=0% / 6%)", f"{s['sharpe_rf0']:.2f} / {s['sharpe']:.2f}")
    c4.metric("Max Drawdown", f"{s['max_drawdown']:.2%}")
    c5.metric("Days / Avg Capital", f"{s['exposure']:.1%} / {s['avg_capital_invested_pct']:.1%}")

    c6, c7, c8, c9, c10 = st.columns(5)
    c6.metric("Final Equity (6% cash)", f"₹{s['final_equity_with_cash']:,.0f}")
    c7.metric("Trades (Win%)", f"{s['trade_count']} ({s['win_rate']:.1%})")
    c8.metric("Raw Gross PnL", f"₹{s['raw_gross_pnl_inr']:,.0f}")
    c9.metric("Total Costs (Equity)", f"₹{s['total_costs_inr']:,.0f}")
    c10.metric("Target Months (+1.5%)", f"{s['months_hitting_target_count']}")

    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity"], name="RELIANCE 5F (0% cash)", line={"width": 2.5, "color": "#2563eb"}))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity_with_cash"], name="RELIANCE 5F (6% cash)", line={"width": 2, "dash": "dot", "color": "#0ea5e9"}))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_equity"], name="Buy & Hold (100%)", line={"width": 1.8, "color": "#64748b"}))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_scaled_equity"], name=f"Buy & Hold ({s['avg_capital_invested_pct']:.1%} avg capital)", line={"width": 1.5, "dash": "dash", "color": "#94a3b8"}))
    fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["sma200_equity"], name="200-Day SMA Rule", line={"width": 1.5, "color": "#f59e0b"}))
    fig_eq.update_layout(title=f"Equity Curve — {label}", yaxis_title="Equity (₹)", height=420)
    st.plotly_chart(fig_eq, width="stretch")

    dd = eq_df["equity"] / eq_df["equity"].cummax() - 1.0
    fig_dd = go.Figure(go.Scatter(x=dd.index, y=dd * 100.0, fill="tozeroy", name="Drawdown %", line={"color": "#dc2626"}))
    fig_dd.update_layout(title="Portfolio Drawdown (%)", yaxis_title="Drawdown (%)", height=250)
    st.plotly_chart(fig_dd, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Benchmarks & Random-Entry Comparison")
        bench_rows = [
            {"Strategy": "System (0% cash)", "CAGR": f"{s['cagr']:.2%}", "Sharpe (6%)": f"{s['sharpe']:.2f}", "Max DD": f"{s['max_drawdown']:.2%}", "Exposure": f"{s['exposure']:.1%} days / {s['avg_capital_invested_pct']:.1%} cap"},
            {"Strategy": "System (6% cash)", "CAGR": f"{s['cagr_with_cash']:.2%}", "Sharpe (6%)": f"{s['sharpe_with_cash']:.2f}", "Max DD": f"{s['max_drawdown_with_cash']:.2%}", "Exposure": f"{s['exposure']:.1%} days / {s['avg_capital_invested_pct']:.1%} cap"},
        ]
        for k in ("buy_and_hold", "buy_and_hold_scaled", "sma200"):
            if k in b:
                bk = b[k]
                bench_rows.append({"Strategy": bk["name"], "CAGR": f"{bk['cagr']:.2%}", "Sharpe (6%)": f"{bk['sharpe']:.2f}", "Max DD": f"{bk['max_drawdown']:.2%}", "Exposure": f"{bk['exposure']:.1%}"})
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        if "random_entry" in b:
            re = b["random_entry"]
            st.caption(
                f"1,000 Full-Rule Random-Entry Runs (exp {re['mean_random_exposure']:.1%}, avg trades {re['mean_random_trades']:.1f}, perm stop {re['permanent_stop_rate']:.1%}): "
                f"CAGR median {re['median_cagr']:.2%} [{re['p05_cagr']:.2%}, {re['p95_cagr']:.2%}] (sys {re['system_cagr_percentile']:.1f}%ile); "
                f"Max DD median {re['median_max_drawdown']:.2%} (sys {re['system_max_drawdown_percentile']:.1f}%ile); "
                f"Sharpe(6%) median {re['median_sharpe']:.2f} (sys {re['system_sharpe_percentile']:.1f}%ile)."
            )
        if boot:
            st.caption(f"Block-Bootstrap 90% CI: CAGR [{boot['cagr_p05']:.2%}, {boot['cagr_p95']:.2%}], Sharpe(6%) [{boot['sharpe_p05']:.2f}, {boot['sharpe_p95']:.2f}].")

    with col_b:
        st.subheader("Annual Returns")
        ann_disp = annual_df.copy()
        ann_disp["return_pct"] = ann_disp["return_pct"].map(lambda v: f"{v:.2%}")
        ann_disp["max_drawdown"] = ann_disp["max_drawdown"].map(lambda v: f"{v:.2%}")
        st.dataframe(ann_disp, width="stretch", hide_index=True)

    if not monthly_df.empty:
        piv = monthly_df.pivot(index="year", columns="month", values="return_pct") * 100.0
        fig_hm = px.imshow(
            piv,
            color_continuous_scale=["#dc2626", "#f8fafc", "#16a34a"],
            color_continuous_midpoint=0.0,
            text_auto=".2f",
            labels={"x": "Month", "y": "Year", "color": "Return (%)"},
            title="Monthly Returns Heatmap (%)",
        )
        fig_hm.update_layout(height=max(260, 44 * len(piv)))
        st.plotly_chart(fig_hm, width="stretch")


def render_trades_page() -> None:
    st.header("Trade Log & Single-Stock Costs")
    pkey = st.selectbox("Period", ["holdout", "validation", "train", "full"], index=0)
    trades = load_csv_output(f"{pkey}/trades.csv")
    if trades.empty:
        st.warning("No trades in this period.")
        return

    c1, c2 = st.columns(2)
    rules = ["All"] + sorted(trades["exit_rule"].dropna().unique().tolist())
    sel_rule = c1.selectbox("Filter by Exit Rule", rules)
    outcome = c2.selectbox("Filter by Outcome", ["All", "Winners", "Losers"])

    filtered = trades.copy()
    if sel_rule != "All":
        filtered = filtered[filtered["exit_rule"] == sel_rule]
    if outcome == "Winners":
        filtered = filtered[filtered["net_pnl"] > 0]
    elif outcome == "Losers":
        filtered = filtered[filtered["net_pnl"] <= 0]

    st.metric("Filtered Trades", f"{len(filtered)}", f"Net PnL ₹{filtered['net_pnl'].sum():,.2f}")
    st.dataframe(filtered, width="stretch", hide_index=True)


def render_factors_page() -> None:
    st.header("Factors & Own-Factor Story: NSE Delivery Conviction")
    st.markdown(
        """
        **What is Delivery Percentage?** On NSE, total traded volume splits into intraday square-offs and **delivery quantity** (shares actually taken into or sold out of demat accounts).  
        **Why Delivery Conviction (`F5`)?** When `delivery %` spikes unusually high relative to its previous 20-day baseline on an up-day (`close > prev_close`), real institutional/positional buyers are accumulating (`+score`); on a down-day, conviction sellers are distributing (`-score`).  
        **Formula:** `clip(((delivery% - prev_20d_mean) / prev_20d_std) × sign(daily_return) / 2, -1, +1)`.
        """
    )

    ft_summary = load_csv_output("factor_tests/summary.csv")
    ft_corr = load_csv_output("factor_tests/correlation.csv").set_index("Unnamed: 0")
    ft_corr.index.name = "factor"
    ft_buckets = load_csv_output("factor_tests/buckets.csv")

    st.subheader("Training Diagnostics (2012–2021 Only, 5-Day Forward Return)")
    st.dataframe(ft_summary, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        f5_b = ft_buckets[ft_buckets["factor"] == "f5_delivery"]
        if not f5_b.empty:
            fig_f5 = px.bar(
                f5_b,
                x="bucket",
                y="mean_5d_return",
                color="mean_5d_return",
                color_continuous_scale=["#dc2626", "#cbd5e1", "#16a34a"],
                color_continuous_midpoint=0.0,
                title="Own Factor (F5 Delivery Conviction) Quintiles — Training 5d Return",
            )
            st.plotly_chart(fig_f5, width="stretch")

    with c2:
        ab_period = st.selectbox("Ablation Period (Thresholds Fixed)", ["holdout", "validation", "train"], index=0)
        ab_df = load_csv_output(f"{ab_period}/ablation.csv")
        fig_ab = px.bar(
            ab_df[ab_df["dropped_factor"].notna()],
            x="dropped_factor",
            y="delta_sharpe",
            color="delta_sharpe",
            color_continuous_scale=["#16a34a", "#cbd5e1", "#dc2626"],
            color_continuous_midpoint=0.0,
            title=f"Leave-One-Factor-Out ΔSharpe ({ab_period.title()})",
        )
        st.plotly_chart(fig_ab, width="stretch")

    st.subheader(f"Ablation Table ({ab_period.title()})")
    st.caption("ΔSharpe = Sharpe(without factor) - Sharpe(baseline): negative means removing the factor hurt Sharpe (factor helped); positive means removing it helped (factor hurt).")
    st.dataframe(ab_df, width="stretch", hide_index=True)

    fig_corr = px.imshow(ft_corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f", title="Factor Correlation Matrix (Training)")
    st.plotly_chart(fig_corr, width="stretch")


def render_risk_page() -> None:
    st.header("Risk Limits, Real Firing Examples & Stress Tests")
    pkey = st.selectbox("Period", ["holdout", "validation", "train", "full"], index=2)
    payload = load_json_output(f"{pkey}/summary.json")
    r = payload["risk"]
    stress_df = load_csv_output(f"{pkey}/stress_tests.csv")
    trades_df = load_csv_output(f"{pkey}/trades.csv")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Drawdown Pauses (≥8%)", f"{r['pause_count']}")
    c2.metric("Permanent Stop (≥10% vs ₹10L)", "TRIGGERED" if r["permanent_stop_triggered"] else "No")
    c3.metric("Worst Trade (%)", f"{r['worst_trade_pct']:.2%}")
    c4.metric("Worst Trade (₹)", f"₹{r['worst_trade_inr']:,.0f}")

    st.subheader("Real Dates Where Hard Risk Rules Fired")
    if r["pause_events"]:
        for ev in r["pause_events"]:
            st.warning(
                f"**8% Drawdown Pause Fired on `{ev['date']}`:** Portfolio equity fell to ₹{ev['equity']:,.0f} "
                f"from peak ₹{ev['peak_equity']:,.0f} ({ev['dd_from_peak']:.2%}). System exited, paused entries for 20 trading days, "
                f"and cut risk/position size in half (`0.5%` risk / `15%` cap) until recovering past the peak."
            )
    else:
        st.info("No 8% drawdown pause triggered in this sub-period.")

    if not trades_df.empty:
        risk_exits = trades_df[trades_df["exit_rule"].isin(["ATR_STOP", "DRAWDOWN_PAUSE_EXIT", "TIME_EXIT_20D", "PERMANENT_STOP"])]
        if not risk_exits.empty:
            st.markdown("**Sample Risk-Triggered Trade Exits (ATR Stops, Drawdown Exits, 20-Day Time Exits):**")
            st.dataframe(risk_exits.head(10), width="stretch", hide_index=True)

    st.subheader("Slippage Stress Test (1×, 2×, 3× Slippage on Top of Equity Delivery STT)")
    st.dataframe(stress_df, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="5-Factor System — RELIANCE.NS", layout="wide")
    st.title("5-Factor Trading Decision System — RELIANCE.NS")
    st.caption("Long-only daily equity delivery system with NSE Delivery Conviction (F5), 30% position cap, and offline Phase 0 NSE data verification. Dividends excluded.")

    pages = {
        "Today": render_today_page,
        "Performance": render_performance_page,
        "Trades": render_trades_page,
        "Factors (F5 Story)": render_factors_page,
        "Risk & Stress": render_risk_page,
    }
    choice = st.sidebar.radio("Navigation", list(pages.keys()), index=0)
    try:
        pages[choice]()
    except MissingOutputsError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
