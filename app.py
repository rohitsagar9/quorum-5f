"""Storytelling Streamlit + Plotly dashboard for the RELIANCE.NS 5-Factor Trading Decision System."""

from __future__ import annotations

import copy
import datetime as dt_mod
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.backtest import run_backtest
from src.data import load_cached_dataset, load_config
from src.factors import compute_all_factors
from src.metrics import compute_cagr, compute_max_drawdown

OUTPUTS_DIR = Path("outputs")
FACTOR_LABELS = {
    "f1_rel_strength": "F1: Relative Strength (63d vs Nifty)",
    "f2_trend": "F2: Trend (Close vs SMA100 / ATR14)",
    "f3_pullback": "F3: Pullback (RSI5 in Uptrends)",
    "f4_fear": "F4: Market Fear (India VIX)",
    "f5_delivery": "F5: Delivery Conviction (Own Factor)",
}
PERIOD_OPTIONS = {
    "Holdout (2024–2026)": "holdout",
    "Validation (2022–2023)": "validation",
    "Training (2012–2021)": "train",
    "Full History (2012–2026)": "full",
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


def _inject_theme_css() -> None:
    st.markdown(
        """
        <style>
        .hero-banner {
            padding: 16px 20px;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            margin-bottom: 14px;
            border: 1px solid #334155;
        }
        .hero-title { font-size: 24px; font-weight: 700; margin: 0 0 4px 0; }
        .hero-sub { font-size: 13.5px; color: #cbd5e1; margin: 0; }
        .chapter-pill {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #2563eb;
            background: #eff6ff;
            padding: 3px 9px;
            border-radius: 999px;
            margin-bottom: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero_strip() -> None:
    latest = load_json_output("latest_decision.json")
    hold = load_json_output("holdout/summary.json")["summary"]
    full = load_json_output("full/summary.json")["summary"]

    st.markdown(
        "<div class='hero-banner'>"
        "<div class='hero-title'>RELIANCE.NS · 5-Factor Trading Decision System</div>"
        "<p class='hero-sub'>Causal daily equity delivery system · NSE Delivery Conviction (F5) · "
        "30% position cap · Frozen 2012–2021 thresholds before 2024–2026 holdout · Dividends excluded</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1, st.container(border=True):
        st.metric(f"Latest Signal ({latest['date']})", latest["action"], f"Composite {latest['composite']:+.3f}")
    with k2, st.container(border=True):
        st.metric("Unseen Holdout (2024–2026)", f"₹{hold['final_equity']:,.0f}", f"{hold['cagr']:.2%} CAGR (0% cash)")
    with k3, st.container(border=True):
        st.metric("Holdout Drawdown vs 100% B&H", f"{hold['max_drawdown']:.2%}", "vs -27.64% Buy & Hold")
    with k4, st.container(border=True):
        st.metric("15-Yr Max DD (2012–2026)", f"{full['max_drawdown']:.2%}", f"Worst trade {full['worst_trade_pct']:.2%}")


def _chapter_header(step: str, title: str, subtitle: str) -> None:
    st.markdown(f"<span class='chapter-pill'>{step}</span>", unsafe_allow_html=True)
    st.subheader(title)
    st.caption(subtitle)


def render_today_page() -> None:
    """Chapter 1: Single readable decision screen (Action, 5 scores, Reason, Stop, Quantity)."""
    _chapter_header(
        "Chapter 1 · Live Decision",
        "Today's Decision Screen — RELIANCE.NS",
        "Every close updates the five [-1, +1] factor scores to issue a clear next-open order with planned stop and quantity.",
    )
    latest = load_json_output("latest_decision.json")
    action = latest["action"]
    color_map = {"BUY": "#16a34a", "SELL": "#dc2626", "HOLD": "#2563eb", "STAY OUT": "#475569"}
    badge_color = color_map.get(action, "#475569")

    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.4, 1, 1, 1, 1])
        c1.markdown(
            f"<div style='padding:14px;border-radius:10px;background:{badge_color};color:white;text-align:center;'>"
            f"<div style='font-size:11px;letter-spacing:0.06em;opacity:0.9;'>ACTION ({latest['date']})</div>"
            f"<div style='font-size:28px;font-weight:700;'>{action}</div></div>",
            unsafe_allow_html=True,
        )
        c2.metric("Composite Score", f"{latest['composite']:+.3f}")
        c3.metric("Close Price", f"₹{latest['close']:.2f}")
        stop_txt = f"₹{latest['planned_stop']:.2f}" if float(latest["planned_stop"]) > 0 else "—"
        c4.metric("ATR Stop (2×ATR14)", stop_txt)
        c5.metric("Planned Quantity", f"{int(latest['planned_qty']):,} sh")
        st.info(f"**Decision Rule (`{latest['rule']}`):** {latest['reason']}")

    entry_thr = float(latest["entry_threshold"])
    exit_thr = float(latest["exit_threshold"])
    comp = float(latest["composite"])

    col_l, col_r = st.columns([1, 1.35])
    with col_l, st.container(border=True):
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
                    "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.8, "value": entry_thr},
                },
            )
        )
        fig_g.update_layout(height=300, margin={"t": 55, "b": 10, "l": 25, "r": 25})
        st.plotly_chart(fig_g, width="stretch")

    with col_r, st.container(border=True):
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
            title="Five Causal Factor Scores on Latest Trading Day",
        )
        fig_b.update_layout(height=300, coloraxis_showscale=False, margin={"t": 45, "b": 10, "l": 10, "r": 15})
        st.plotly_chart(fig_b, width="stretch")


def extract_day_explanation(
    decisions_df: pd.DataFrame, target_date: dt_mod.date | str
) -> tuple[pd.Series, bool]:
    """Return decision row for `target_date` (or nearest prior trading day) and exact-match flag."""
    ds = decisions_df.copy()
    ds["date_dt"] = pd.to_datetime(ds["date"]).dt.date
    target_d = pd.Timestamp(target_date).date()
    exact = ds[ds["date_dt"] == target_d]
    if not exact.empty:
        return exact.iloc[0], True
    prior = ds[ds["date_dt"] <= target_d]
    row = prior.iloc[-1] if not prior.empty else ds.iloc[0]
    return row, False


def render_explain_day_page() -> None:
    """Chapter 2: Date picker inspecting saved factor scores, composite, thresholds, action, rule, and reason."""
    _chapter_header(
        "Chapter 2 · Audit Any Date",
        "Explain a Day — Decision Replay",
        "Pick any date from 2012–2026 to inspect the exact factor readings, composite vs frozen thresholds, and rule reason.",
    )
    decisions = load_csv_output("full/decisions.csv")
    summary = load_json_output("full/summary.json")
    entry_thr = float(summary["entry_threshold"])
    exit_thr = float(summary["exit_threshold"])
    dates = pd.to_datetime(decisions["date"]).dt.date

    with st.container(border=True):
        picked = st.date_input("Pick a date", value=dates.max(), min_value=dates.min(), max_value=dates.max())
        row, is_exact = extract_day_explanation(decisions, picked)
        if not is_exact:
            st.caption(f"{picked} is not an NSE trading day; showing nearest prior session `{row['date']}`.")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Trading Date", str(row["date"]))
        c2.metric("Action", str(row["action"]))
        comp = float(row["composite"])
        c3.metric("Composite", f"{comp:+.3f}" if pd.notna(comp) else "NaN")
        c4.metric("Entry / Exit Thr", f"{entry_thr:+.3f} / {exit_thr:+.3f}")
        c5.metric("Rule", str(row["rule"]))
        st.info(f"**Reason:** {row['reason']}")

    with st.container(border=True):
        scores_df = pd.DataFrame(
            [
                {"Factor": label, "Score": float(row[col]) if pd.notna(row[col]) else 0.0}
                for col, label in FACTOR_LABELS.items()
            ]
        )
        fig = px.bar(
            scores_df,
            x="Score",
            y="Factor",
            orientation="h",
            range_x=[-1, 1],
            color="Score",
            color_continuous_scale=["#dc2626", "#cbd5e1", "#16a34a"],
            color_continuous_midpoint=0.0,
            text=scores_df["Score"].map(lambda v: f"{v:+.3f}"),
            title=f"Five Factor Scores on {row['date']}",
        )
        fig.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")


def render_performance_page() -> None:
    """Chapter 3: Story of performance vs 100% Buy & Hold, Capital-Scaled Buy & Hold, SMA200, and Random Entries."""
    _chapter_header(
        "Chapter 3 · Historical Performance",
        "Backtest Performance vs. Benchmarks (Dividends Excluded)",
        "Compare the frozen system against 100% Buy & Hold, capital-matched Buy & Hold, 200-Day SMA, and 1,000 random entries.",
    )
    label = st.pills("Period", list(PERIOD_OPTIONS.keys()), default="Holdout (2024–2026)", key="perf_pills")
    label = label or "Holdout (2024–2026)"
    pkey = PERIOD_OPTIONS[label]

    payload = load_json_output(f"{pkey}/summary.json")
    s = payload["summary"]
    b = payload["benchmarks"]
    boot = payload.get("bootstrap", {})

    eq_df = load_csv_output(f"{pkey}/equity_curve.csv", parse_dates=["date"]).set_index("date")
    annual_df = load_csv_output(f"{pkey}/annual_returns.csv")
    monthly_df = load_csv_output(f"{pkey}/monthly_returns.csv")

    if pkey == "holdout":
        st.info(
            f"**Holdout Headline Takeaway:** The frozen system returned **{s['cagr']:.2%}** CAGR (**{s['max_drawdown']:.2%}** Max DD; "
            f"**{s['cagr_with_cash']:.2%}** with 6% idle cash). It beat **100% Buy & Hold ({b['buy_and_hold']['cagr']:.2%} CAGR, "
            f"{b['buy_and_hold']['max_drawdown']:.2%} Max DD)**, but lost to **capital-matched {s['avg_capital_invested_pct']:.1%} Buy & Hold "
            f"({b['buy_and_hold_scaled']['cagr']:.2%} CAGR, {b['buy_and_hold_scaled']['max_drawdown']:.2%} Max DD)**."
        )

    with st.container(border=True):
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
        c9.metric("Total Costs", f"₹{s['total_costs_inr']:,.0f}")
        c10.metric("Target Months (+1.5%)", f"{s['months_hitting_target_count']}")

    with st.container(border=True):
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity"], name="RELIANCE 5F (0% cash)", line={"width": 2.5, "color": "#2563eb"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity_with_cash"], name="RELIANCE 5F (6% cash)", line={"width": 2, "dash": "dot", "color": "#0ea5e9"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_equity"], name="Buy & Hold (100%)", line={"width": 1.8, "color": "#64748b"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_scaled_equity"], name=f"Buy & Hold ({s['avg_capital_invested_pct']:.1%} avg capital)", line={"width": 1.8, "dash": "dash", "color": "#f59e0b"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["sma200_equity"], name="200-Day SMA Rule", line={"width": 1.4, "color": "#94a3b8"}))
        fig_eq.update_layout(title=f"Equity Curve — {label}", yaxis_title="Equity (₹)", height=400)
        st.plotly_chart(fig_eq, width="stretch")

        dd = eq_df["equity"] / eq_df["equity"].cummax() - 1.0
        fig_dd = go.Figure(go.Scatter(x=dd.index, y=dd * 100.0, fill="tozeroy", name="Drawdown %", line={"color": "#dc2626"}))
        fig_dd.update_layout(title="Portfolio Drawdown (%)", yaxis_title="Drawdown (%)", height=230)
        st.plotly_chart(fig_dd, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a, st.container(border=True):
        st.markdown("**Benchmarks & Null Hypothesis**")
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
                f"1,000 Random-Entry Runs: CAGR median {re['median_cagr']:.2%} (sys {re['system_cagr_percentile']:.1f}%ile); "
                f"Sharpe(6%) median {re['median_sharpe']:.2f} (sys {re['system_sharpe_percentile']:.1f}%ile). "
                f"Comparability caveat: random runs averaged {re['mean_random_trades']:.1f} trades vs system's {s['trade_count']} trades, so turnover is not matched."
            )
        if boot:
            st.caption(f"Block-Bootstrap 90% CI: CAGR [{boot['cagr_p05']:.2%}, {boot['cagr_p95']:.2%}], Sharpe(6%) [{boot['sharpe_p05']:.2f}, {boot['sharpe_p95']:.2f}].")

    with col_b, st.container(border=True):
        st.markdown("**Year-by-Year System Returns**")
        ann_disp = annual_df.copy()
        ann_disp["return_pct"] = ann_disp["return_pct"].map(lambda v: f"{v:.2%}")
        ann_disp["max_drawdown"] = ann_disp["max_drawdown"].map(lambda v: f"{v:.2%}")
        st.dataframe(ann_disp, width="stretch", hide_index=True)

    if not monthly_df.empty:
        with st.container(border=True):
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
    """Chapter 4: Complete trade ledger with rule & outcome filtering."""
    _chapter_header(
        "Chapter 4 · Trade Ledger",
        "Executed Trades & Exit Rules",
        "Inspect every entry, stop price, exit trigger, holding days, and equity-delivery cost per trade.",
    )
    pkey = st.pills("Period", ["holdout", "validation", "train", "full"], default="holdout", key="trades_pills") or "holdout"
    trades = load_csv_output(f"{pkey}/trades.csv")
    if trades.empty:
        st.warning("No trades in this period.")
        return

    with st.container(border=True):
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

        m1, m2, m3 = st.columns(3)
        m1.metric("Filtered Trades", f"{len(filtered)}")
        m2.metric("Win Rate", f"{(filtered['net_pnl'] > 0).mean():.1%}" if len(filtered) else "0.0%")
        m3.metric("Total Net PnL", f"₹{filtered['net_pnl'].sum():,.2f}")
        st.dataframe(filtered, width="stretch", hide_index=True)


def compute_cost_breakdown_from_trades(trades: pd.DataFrame) -> dict[str, float]:
    """Compute Gross PnL, Total Costs, and Net PnL directly from a saved trades DataFrame."""
    if trades.empty:
        return {"gross_pnl": 0.0, "total_costs": 0.0, "explicit_costs": 0.0, "slippage_costs": 0.0, "net_pnl": 0.0}
    return {
        "gross_pnl": float(trades["raw_gross_pnl"].sum()),
        "total_costs": float(trades["costs"].sum()),
        "explicit_costs": float(trades["explicit_costs"].sum()),
        "slippage_costs": float(trades["slippage_costs"].sum()),
        "net_pnl": float(trades["net_pnl"].sum()),
    }


def render_costs_page() -> None:
    """Chapter 5: How statutory equity delivery STT + fees impacted gross vs net PnL."""
    _chapter_header(
        "Chapter 5 · Cost Drag Diagnosis",
        "Gross PnL vs. Equity Delivery Costs vs. Net PnL",
        "Single-stock delivery trades incur 0.1% STT on BOTH buy and sell plus stamp duty, NSE/SEBI/GST, DP fees, and 0.05%/side slippage.",
    )
    pkey = st.pills("Period", ["full", "holdout", "validation", "train"], default="full", key="costs_pills") or "full"
    trades = load_csv_output(f"{pkey}/trades.csv")
    stats = compute_cost_breakdown_from_trades(trades)

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Gross PnL", f"₹{stats['gross_pnl']:,.0f}")
        c2.metric("Total Costs", f"₹{stats['total_costs']:,.0f}")
        c3.metric("Explicit Statutory vs Slippage", f"₹{stats['explicit_costs']:,.0f} / ₹{stats['slippage_costs']:,.0f}")
        c4.metric("Realized Net PnL", f"₹{stats['net_pnl']:,.0f}")

    with st.container(border=True):
        bar_df = pd.DataFrame(
            [
                {"Component": "Raw Gross PnL", "Amount (₹)": stats["gross_pnl"]},
                {"Component": "Total Costs", "Amount (₹)": stats["total_costs"]},
                {"Component": "Net PnL", "Amount (₹)": stats["net_pnl"]},
            ]
        )
        fig = px.bar(
            bar_df,
            x="Component",
            y="Amount (₹)",
            color="Component",
            color_discrete_map={"Raw Gross PnL": "#2563eb", "Total Costs": "#f59e0b", "Net PnL": "#dc2626" if stats["net_pnl"] < 0 else "#16a34a"},
            text=bar_df["Amount (₹)"].map(lambda v: f"₹{v:,.0f}"),
            title=f"Gross PnL vs. Total Costs vs. Net PnL ({pkey})",
        )
        fig.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig, width="stretch")


def render_factors_page() -> None:
    """Chapter 6: Own Factor (NSE Delivery Conviction) story + 3-period Factor Scorecard."""
    _chapter_header(
        "Chapter 6 · Factor Story & Scorecard",
        "NSE Delivery Conviction (`F5`) & Honest Factor Attribution",
        "F5 measures whether unusual NSE delivery settlement aligns with price direction. Ablation reveals honestly when it helped and when it didn't.",
    )
    with st.container(border=True):
        st.markdown(
            "**What is Delivery Percentage?** NSE splits volume into intraday churn and **delivery quantity** (shares settled in demat accounts). "
            "`F5` computes `clip(((delivery% - prev_20d_mean) / prev_20d_std) × sign(daily_ret) / 2, -1, +1)`. "
            "**Honest finding:** On training data (`2012–2021`), the composite signal was weak and slightly negative (`rho = -0.102`, `2/10` positive years); "
            "**F5 helped only in Validation** (`+1.72pp` CAGR, `+1.16` Sharpe) and slightly hurt Train (`-0.08pp`) and Holdout (`-0.42pp`)."
        )

    # Build 3-period factor scorecard dynamically from outputs/*/ablation.csv
    score_rows: dict[str, dict[str, Any]] = {}
    for pkey, plabel in [("train", "Train"), ("validation", "Validation"), ("holdout", "Holdout")]:
        ab = load_csv_output(f"{pkey}/ablation.csv")
        base_c = float(ab.loc[ab["dropped_factor"].isna(), "cagr"].iloc[0])
        base_s = float(ab.loc[ab["dropped_factor"].isna(), "sharpe"].iloc[0])
        for _, r in ab[ab["dropped_factor"].notna()].iterrows():
            fcol = str(r["dropped_factor"])
            dc = (base_c - float(r["cagr"])) * 100.0
            ds = base_s - float(r["sharpe"])
            rec = score_rows.setdefault(fcol, {"Factor": FACTOR_LABELS.get(fcol, fcol), "helped": 0})
            rec[f"{plabel} CAGR/Sh"] = f"{dc:+.2f}pp / {ds:+.2f}"
            if ds > 0:
                rec["helped"] += 1

    with st.container(border=True):
        st.markdown("**Three-Period Factor Scorecard (`outputs/*/ablation.csv`, positive = factor helped)**")
        sc_df = pd.DataFrame(
            [
                {
                    "Factor": v["Factor"],
                    "Train (2012–2021)": v["Train CAGR/Sh"],
                    "Validation (2022–2023)": v["Validation CAGR/Sh"],
                    "Holdout (2024–2026)": v["Holdout CAGR/Sh"],
                    "Helped In": f"{v['helped']} of 3",
                }
                for v in score_rows.values()
            ]
        )
        st.dataframe(sc_df, width="stretch", hide_index=True)

    ft_summary = load_csv_output("factor_tests/summary.csv")
    ft_corr = load_csv_output("factor_tests/correlation.csv").set_index("Unnamed: 0")
    ft_corr.index.name = "factor"
    ft_buckets = load_csv_output("factor_tests/buckets.csv")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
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

    with c2, st.container(border=True):
        ab_period = st.pills("Ablation Period", ["holdout", "validation", "train"], default="holdout", key="ab_pills") or "holdout"
        ab_df = load_csv_output(f"{ab_period}/ablation.csv")
        fig_ab = px.bar(
            ab_df[ab_df["dropped_factor"].notna()],
            x="dropped_factor",
            y="delta_sharpe",
            color="delta_sharpe",
            color_continuous_scale=["#16a34a", "#cbd5e1", "#dc2626"],
            color_continuous_midpoint=0.0,
            title=f"ΔSharpe When Dropping Each Factor ({ab_period.title()})",
        )
        st.plotly_chart(fig_ab, width="stretch")

    with st.container(border=True):
        st.markdown("**Training Standalone Factor Diagnostics (2012–2021 Only)**")
        st.dataframe(ft_summary, width="stretch", hide_index=True)
        fig_corr = px.imshow(ft_corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f", title="Training Factor Correlation Matrix")
        st.plotly_chart(fig_corr, width="stretch")


def render_risk_page() -> None:
    """Chapter 7: Hard risk controls firing on real dates + slippage stress tests."""
    _chapter_header(
        "Chapter 7 · Risk Controls & Real Triggers",
        "Risk Limits Firing on Real Dates & Slippage Stress",
        "The 30% position cap, 2×ATR14 stops, and 8% drawdown pauses capped 15-year max drawdown at -9.99% (vs -45.09% Buy & Hold).",
    )
    pkey = st.pills("Period", ["holdout", "validation", "train", "full"], default="holdout", key="risk_pills") or "holdout"
    payload = load_json_output(f"{pkey}/summary.json")
    r = payload["risk"]
    stress_df = load_csv_output(f"{pkey}/stress_tests.csv")
    trades_df = load_csv_output(f"{pkey}/trades.csv")

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Drawdown Pauses (≥8%)", f"{r['pause_count']}")
        c2.metric("Permanent Stop (≥10% vs ₹10L)", "TRIGGERED" if r["permanent_stop_triggered"] else "No")
        c3.metric("Worst Trade (%)", f"{r['worst_trade_pct']:.2%}")
        c4.metric("Worst Trade (₹)", f"₹{r['worst_trade_inr']:,.0f}")

    with st.container(border=True):
        st.markdown("**Real Dates Where the 8% Drawdown Pause Fired**")
        if r["pause_events"]:
            for ev in r["pause_events"]:
                st.warning(
                    f"**Pause Fired on `{ev['date']}`:** Equity ₹{ev['equity']:,.0f} vs peak ₹{ev['peak_equity']:,.0f} "
                    f"({ev['dd_from_peak']:.2%}). System exited, paused entries for 20 days, and cut size to 15% cap / 0.5% risk."
                )
        else:
            st.info("No 8% drawdown pause triggered in this sub-period.")

        st.caption(
            "Pre-cost 1.00% risk budget held on every entry; net loss slightly exceeded 1.00% of equity at entry (max -1.08%) "
            "on stopped trades because double-sided equity STT + slippage add ~0.05–0.08% equity cost on exit."
        )

    if not trades_df.empty:
        risk_exits = trades_df[trades_df["exit_rule"].isin(["ATR_STOP", "DRAWDOWN_PAUSE_EXIT", "TIME_EXIT_20D", "PERMANENT_STOP"])]
        if not risk_exits.empty:
            with st.container(border=True):
                st.markdown("**Sample Risk-Triggered Trade Exits**")
                st.dataframe(risk_exits.head(10), width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown("**Slippage Stress Test (1×, 2×, 3× Base 0.05%/side Slippage)**")
        st.dataframe(stress_df, width="stretch", hide_index=True)


@st.cache_data(show_spinner=False)
def _load_what_if_inputs() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    cfg = load_config("config.yaml")
    market = load_cached_dataset("config.yaml")
    factors = compute_all_factors(market, cfg)
    return cfg, market, factors


def run_exploratory_what_if(
    position_cap_pct: float,
    stop_atr_mult: float,
    period: str = "holdout",
) -> dict[str, Any]:
    """Run an in-memory exploratory backtest on a copied config without writing any files."""
    cfg, market, factors = _load_what_if_inputs()
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy["risk"]["max_position_pct"] = float(position_cap_pct)
    cfg_copy["risk"]["stop_atr_mult"] = float(stop_atr_mult)

    pcfg = cfg_copy["periods"]
    period_bounds = {
        "train": (pcfg["train_start"], pcfg["train_end"]),
        "validation": (pcfg["val_start"], pcfg["val_end"]),
        "holdout": (pcfg["holdout_start"], None),
        "full": (pcfg["train_start"], None),
    }
    start_dt, end_dt = period_bounds[period]
    res = run_backtest(
        market,
        factors,
        cfg_copy,
        entry_threshold=float(cfg_copy["engine"]["entry_threshold"]),
        exit_threshold=float(cfg_copy["engine"]["exit_threshold"]),
        start_date=start_dt,
        end_date=end_dt,
    )
    eq = res.equity_curve["equity"]
    return {
        "equity": eq,
        "final_equity": float(eq.iloc[-1]),
        "cagr": compute_cagr(eq),
        "max_drawdown": compute_max_drawdown(eq),
        "trade_count": len(res.trades),
        "win_rate": float((res.trades["net_pnl"] > 0).mean()) if not res.trades.empty else 0.0,
    }


def render_what_if_page() -> None:
    """Chapter 8: Exploratory sliders for position cap and ATR stop multiple (writes zero files)."""
    _chapter_header(
        "Chapter 8 · Exploratory Sandbox",
        "What-If Risk Sensitivity Explorer",
        "Live in-memory test of how position cap and stop width alter drawdowns and returns without modifying frozen results.",
    )
    st.warning("**Exploratory Only:** Runs `run_backtest` on a copy of `config.yaml` in memory and writes zero files.")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        period = c1.selectbox("Period", ["holdout", "validation", "train", "full"], index=0, key="whatif_period")
        cap_pct = c2.slider("Position Cap (% Equity)", min_value=5, max_value=100, value=30, step=5)
        atr_mult = c3.slider("ATR Stop Multiple", min_value=1.0, max_value=5.0, value=2.0, step=0.5)

        exp_res = run_exploratory_what_if(cap_pct / 100.0, atr_mult, period=period)
        base_summary = load_json_output(f"{period}/summary.json")["summary"]
        base_eq = load_csv_output(f"{period}/equity_curve.csv", parse_dates=["date"]).set_index("date")["equity"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Exploratory Equity", f"₹{exp_res['final_equity']:,.0f}", f"vs ₹{base_summary['final_equity']:,.0f} frozen")
        m2.metric("Exploratory CAGR", f"{exp_res['cagr']:.2%}", f"{exp_res['cagr'] - base_summary['cagr']:+.2%}")
        m3.metric("Exploratory Max DD", f"{exp_res['max_drawdown']:.2%}", f"{exp_res['max_drawdown'] - base_summary['max_drawdown']:+.2%}")
        m4.metric("Trades (Win%)", f"{exp_res['trade_count']} ({exp_res['win_rate']:.1%})")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=base_eq.index, y=base_eq, name="Frozen Baseline (30% cap, 2.0×ATR)", line={"width": 2.2, "color": "#2563eb"}))
        fig.add_trace(go.Scatter(x=exp_res["equity"].index, y=exp_res["equity"], name=f"Exploratory ({cap_pct}% cap, {atr_mult:.1f}×ATR)", line={"width": 2.2, "dash": "dash", "color": "#16a34a"}))
        fig.update_layout(title=f"Exploratory Equity Curve ({period}) — Not Official Headline", yaxis_title="Equity (₹)", height=360)
        st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.set_page_config(page_title="5-Factor System — RELIANCE.NS", page_icon="📈", layout="wide")
    _inject_theme_css()

    pages = {
        "Today": render_today_page,
        "Explain a day": render_explain_day_page,
        "Performance": render_performance_page,
        "Trades": render_trades_page,
        "Costs": render_costs_page,
        "Factors (F5 Story)": render_factors_page,
        "Risk & Stress": render_risk_page,
        "What-if": render_what_if_page,
    }
    choice = st.sidebar.radio("Story Navigation", list(pages.keys()), index=0)
    try:
        _render_hero_strip()
        pages[choice]()
    except MissingOutputsError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
