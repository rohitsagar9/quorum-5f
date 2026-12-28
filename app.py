"""QUORUM — Institutional Storytelling Dashboard for the RELIANCE.NS 5-Factor System."""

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
    "f1_rel_strength": "F1 · Relative Strength",
    "f2_trend": "F2 · Trend (SMA100)",
    "f3_pullback": "F3 · Pullback (RSI5)",
    "f4_fear": "F4 · Market Fear (VIX)",
    "f5_delivery": "F5 · Delivery Conviction",
}
SHORT_FACTOR_LABELS = {
    "f1_rel_strength": "F1 Rel Strength",
    "f2_trend": "F2 Trend",
    "f3_pullback": "F3 Pullback",
    "f4_fear": "F4 VIX Fear",
    "f5_delivery": "F5 Delivery",
}
RADAR_FACTOR_LABELS = {
    "f1_rel_strength": "F1 Rel Str",
    "f2_trend": "F2 Trend",
    "f3_pullback": "F3 Pullback",
    "f4_fear": "F4 Fear",
    "f5_delivery": "F5 Delivery",
}
PERIOD_OPTIONS = {
    "Holdout (2024–2026)": "holdout",
    "Validation (2022–2023)": "validation",
    "Training (2012–2021)": "train",
    "Full History (2012–2026)": "full",
}
NAV_ICONS = {
    "Today": "01 · Today's Decision",
    "Explain a day": "02 · Explain a Day",
    "Performance": "03 · Performance & Maps",
    "Trades": "04 · Trade Ledger",
    "Costs": "05 · Cost Waterfall",
    "Factors (F5 Story)": "06 · Factor Scorecard",
    "Risk & Stress": "07 · Risk Governance",
    "What-if": "08 · What-If Sandbox",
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


def _fmt_inr(value: float, decimals: int = 0) -> str:
    """Format values in Indian numbering (e.g. ₹9,60,910)."""
    sign = "-" if value < 0 else ""
    num = abs(value)
    if decimals > 0:
        s = f"{num:.{decimals}f}"
        whole, frac = s.split(".")
        frac_part = f".{frac}"
    else:
        whole = f"{round(num):.0f}"
        frac_part = ""
    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        whole = ",".join(reversed(groups)) + "," + last3
    return f"{sign}₹{whole}{frac_part}"


def _quorum_logo_svg(size: int = 34) -> str:
    """Geometric 5-factor Quorum emblem representing the 5 weighted signals."""
    return (
        f"<svg width='{size}' height='{size}' viewBox='0 0 36 36' fill='none' xmlns='http://www.w3.org/2000/svg'>"
        "<rect width='36' height='36' rx='9' fill='#0F172A'/>"
        "<rect x='7' y='19' width='3.5' height='10' rx='1.5' fill='#38BDF8'/>"
        "<rect x='12.2' y='13' width='3.5' height='16' rx='1.5' fill='#60A5FA'/>"
        "<rect x='17.4' y='8' width='3.5' height='21' rx='1.5' fill='#FFFFFF'/>"
        "<rect x='22.6' y='14' width='3.5' height='15' rx='1.5' fill='#34D399'/>"
        "<rect x='27.8' y='11' width='3.5' height='18' rx='1.5' fill='#2DD4BF'/>"
        "</svg>"
    )


def _inject_theme_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 2.5rem;
            max-width: 1360px;
        }
        header[data-testid="stHeader"] { background: transparent; }

        /* Executive Sidebar Styling */
        section[data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 4px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 8px;
            padding: 8px 12px;
            margin: 0;
            transition: all 0.15s ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: #F1F5F9;
            border-color: #E2E8F0;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: #0F172A;
            color: #FFFFFF !important;
            border-color: #0F172A;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.12);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none;
        }

        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 4px 2px 14px 2px;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 14px;
        }
        .brand-name {
            font-size: 19px;
            font-weight: 800;
            letter-spacing: 0.06em;
            color: #0F172A;
            line-height: 1.05;
        }
        .brand-sub {
            font-size: 11px;
            font-weight: 600;
            color: #64748B;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-top: 2px;
        }
        .sidebar-spec-card {
            margin-top: 16px;
            padding: 12px 14px;
            border-radius: 10px;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            font-size: 12px;
            color: #475569;
            line-height: 1.65;
        }
        .sidebar-spec-card b { color: #0F172A; }

        /* Top Executive Bar */
        .top-exec-bar {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            padding: 12px 18px;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 18px;
            gap: 12px;
        }
        .top-exec-left { display: flex; align-items: center; gap: 10px; }
        .top-exec-title { font-size: 15px; font-weight: 700; color: #0F172A; letter-spacing: -0.01em; }
        .top-exec-pill {
            font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 999px;
            background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE;
        }
        .top-exec-stats {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: #475569;
        }
        .top-exec-stats b { color: #0F172A; }

        /* Elevated KPI Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 15px 17px;
            height: 118px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 11px;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            white-space: nowrap;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: clamp(17px, 1.45vw, 21px);
            font-weight: 700;
            color: #0F172A;
            line-height: 1.25;
            margin: 4px 0;
            white-space: nowrap;
        }
        .kpi-sub {
            font-size: 11.5px;
            color: #64748B;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .kpi-sub.pos { color: #059669; font-weight: 600; }
        .kpi-sub.neg { color: #DC2626; font-weight: 600; }

        .chapter-tag {
            font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
            color: #2563EB; margin-bottom: 3px;
        }
        .chapter-title {
            font-size: 24px; font-weight: 800; color: #0F172A; margin: 0 0 4px 0; letter-spacing: -0.02em;
        }
        .chapter-sub { font-size: 13.5px; color: #475569; margin: 0 0 16px 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _kpi_card(label: str, value: str, sub: str = "", tone: str = "") -> str:
    tone_cls = f" {tone}" if tone in {"pos", "neg"} else ""
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"<div class='kpi-sub{tone_cls}'>{sub}</div>"
        f"</div>"
    )


def _style_fig(
    fig: go.Figure,
    title: str = "",
    height: int = 350,
    unified_hover: bool = False,
    top_margin: int | None = None,
) -> go.Figure:
    t_margin = top_margin if top_margin is not None else (64 if title else 24)
    title_cfg = (
        {
            "text": title,
            "font": {"size": 14, "color": "#0F172A", "family": "Plus Jakarta Sans, sans-serif"},
            "x": 0.0,
            "xanchor": "left",
            "y": 0.96,
            "yref": "container",
            "yanchor": "top",
        }
        if title
        else None
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        title=title_cfg,
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "size": 12, "color": "#334155"},
        height=height,
        margin={"t": t_margin, "b": 28, "l": 16, "r": 16},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0, "font": {"size": 11}, "title": None},
        hovermode="x unified" if unified_hover else "closest",
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", tickfont={"color": "#475569"})
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#CBD5E1", tickfont={"color": "#475569"})
    return fig


def _render_factor_radar(scores_map: dict[str, float], title: str, height: int = 320) -> go.Figure:
    """5-spoke Spider/Radar chart showing how each factor contributes on [-1, +1]."""
    cats = [RADAR_FACTOR_LABELS[c] for c in FACTOR_LABELS]
    vals = [float(scores_map[c]) if pd.notna(scores_map[c]) else 0.0 for c in FACTOR_LABELS]
    cats_closed = cats + [cats[0]]
    vals_closed = vals + [vals[0]]
    zeros_closed = [0.0] * len(cats_closed)

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=zeros_closed,
            theta=cats_closed,
            mode="lines",
            line={"color": "#CBD5E1", "width": 1.2, "dash": "dot"},
            name="Neutral (0.0)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=vals_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.16)",
            line={"color": "#2563EB", "width": 2.5},
            marker={"size": 7, "color": "#1D4ED8"},
            name="Score",
        )
    )
    fig.update_layout(
        polar={
            "domain": {"x": [0.16, 0.84], "y": [0.05, 0.82]},
            "bgcolor": "#FFFFFF",
            "radialaxis": {"range": [-1, 1], "tickvals": [-1, 0, 1], "gridcolor": "#E2E8F0", "tickfont": {"size": 10, "color": "#64748B"}},
            "angularaxis": {"gridcolor": "#E2E8F0", "tickfont": {"size": 11, "color": "#0F172A"}},
        }
    )
    _style_fig(fig, title=title, height=height, top_margin=74)
    fig.update_layout(margin={"t": 74, "b": 24, "l": 28, "r": 28}, legend={"y": 1.04})
    return fig


def _render_top_bar() -> None:
    latest = load_json_output("latest_decision.json")
    hold = load_json_output("holdout/summary.json")["summary"]
    st.markdown(
        f"<div class='top-exec-bar'>"
        f"<div class='top-exec-left'>"
        f"{_quorum_logo_svg(28)}"
        f"<div class='top-exec-title'>QUORUM · RELIANCE.NS Daily Equity System</div>"
        f"<span class='top-exec-pill'>Frozen Pre-Holdout · ad525e8</span>"
        f"</div>"
        f"<div class='top-exec-stats'>Last Close: <b>{latest['date']}</b> &nbsp;|&nbsp; "
        f"Order: <b>{latest['action']}</b> ({latest['composite']:+.3f}) &nbsp;|&nbsp; "
        f"Holdout: <b>{hold['cagr']:.2%}</b> CAGR / <b>{hold['max_drawdown']:.2%}</b> Max DD</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _chapter_header(step: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='chapter-tag'>{step}</div>"
        f"<div class='chapter-title'>{title}</div>"
        f"<div class='chapter-sub'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def render_today_page() -> None:
    """Chapter 1: Single readable decision screen with Radar + Horizontal Bars + Threshold Dial."""
    _chapter_header(
        "Chapter 01 · Live Signal",
        "Today's Order Decision",
        "Causal next-open order generated from day-close factor scores bounded in [-1, +1] against frozen 2012–2021 percentile thresholds.",
    )
    latest = load_json_output("latest_decision.json")
    action = latest["action"]
    color_map = {"BUY": "#059669", "SELL": "#DC2626", "HOLD": "#1D4ED8", "STAY OUT": "#0F172A"}
    badge_color = color_map.get(action, "#0F172A")

    c1, c2, c3, c4, c5 = st.columns([1.25, 1, 1, 1, 1])
    c1.markdown(
        f"<div style='padding:15px 17px;border-radius:12px;background:{badge_color};color:#FFFFFF;height:118px;display:flex;flex-direction:column;justify-content:space-between;'>"
        f"<div style='font-size:11px;font-weight:700;letter-spacing:0.06em;opacity:0.8;white-space:nowrap;'>NEXT OPEN ({latest['date']})</div>"
        f"<div style='font-size:24px;font-weight:800;font-family:\"JetBrains Mono\",monospace;white-space:nowrap;'>{action}</div>"
        f"<div style='font-size:11.5px;opacity:0.85;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>Rule: {latest['rule']}</div></div>",
        unsafe_allow_html=True,
    )
    c2.markdown(_kpi_card("Composite Score", f"{latest['composite']:+.3f}", f"Entry ≥ {latest['entry_threshold']:+.3f}"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Close Price", _fmt_inr(float(latest["close"]), 2), "NSE Cash (EQ)"), unsafe_allow_html=True)
    stop_txt = _fmt_inr(float(latest["planned_stop"]), 2) if float(latest["planned_stop"]) > 0 else "None"
    c4.markdown(_kpi_card("ATR Stop (2×ATR14)", stop_txt, f"ATR14: ₹{latest['atr14']:.2f}"), unsafe_allow_html=True)
    c5.markdown(_kpi_card("Planned Quantity", f"{int(latest['planned_qty']):,} sh", "1% risk · 30% cap"), unsafe_allow_html=True)

    st.write("")
    st.info(f"**Execution Rationale:** {latest['reason']}")

    entry_thr = float(latest["entry_threshold"])
    exit_thr = float(latest["exit_threshold"])
    comp = float(latest["composite"])

    col_l, col_m, col_r = st.columns([0.92, 1.0, 1.18])
    with col_l, st.container(border=True):
        fig_g = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=comp,
                number={"valueformat": "+.3f", "font": {"size": 30, "color": "#0F172A", "family": "JetBrains Mono"}},
                gauge={
                    "axis": {"range": [-1, 1], "tickvals": [-1, -0.5, 0, 0.5, 1], "tickcolor": "#94A3B8"},
                    "bar": {"color": badge_color},
                    "steps": [
                        {"range": [-1, exit_thr], "color": "#FEE2E2"},
                        {"range": [exit_thr, entry_thr], "color": "#F1F5F9"},
                        {"range": [entry_thr, 1], "color": "#DCFCE7"},
                    ],
                    "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.85, "value": entry_thr},
                },
            )
        )
        _style_fig(fig_g, title="Signal Threshold Dial", height=320, top_margin=52)
        fig_g.update_layout(margin={"t": 52, "b": 12, "l": 20, "r": 20})
        st.plotly_chart(fig_g, width="stretch")

    with col_m, st.container(border=True):
        radar_fig = _render_factor_radar(latest, "5-Factor Quorum Fingerprint", height=320)
        st.plotly_chart(radar_fig, width="stretch")

    with col_r, st.container(border=True):
        scores_df = pd.DataFrame(
            [{"Factor": RADAR_FACTOR_LABELS[c], "Score": float(latest[c])} for c in FACTOR_LABELS]
        )
        fig_b = px.bar(
            scores_df,
            x="Score",
            y="Factor",
            orientation="h",
            range_x=[-1.85, 1.55],
            color="Score",
            color_continuous_scale=["#DC2626", "#E2E8F0", "#059669"],
            color_continuous_midpoint=0.0,
            text=scores_df["Score"].map(lambda v: f"{v:+.3f}"),
        )
        fig_b.add_vline(x=0.0, line_color="#94A3B8", line_width=1)
        fig_b.update_traces(textposition="outside", cliponaxis=False)
        _style_fig(fig_b, title="Factor Contributions", height=320, top_margin=52)
        fig_b.update_xaxes(tickvals=[-1, 0, 1], tickangle=0, title_text="Score [-1, +1]")
        fig_b.update_layout(coloraxis_showscale=False, yaxis_title="", margin={"t": 52, "b": 40, "l": 10, "r": 18})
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
    """Chapter 2: Replay any historical day with radar fingerprint + bars + rule trace."""
    _chapter_header(
        "Chapter 02 · Daily Decision Replay",
        "Explain a Day",
        "Select any session from 2012–2026 to inspect the exact 5-factor quorum fingerprint, thresholds, and trade rationale.",
    )
    decisions = load_csv_output("full/decisions.csv")
    summary = load_json_output("full/summary.json")
    entry_thr = float(summary["entry_threshold"])
    exit_thr = float(summary["exit_threshold"])
    dates = pd.to_datetime(decisions["date"]).dt.date

    picked = st.date_input("Select trading date", value=dates.max(), min_value=dates.min(), max_value=dates.max())
    row, is_exact = extract_day_explanation(decisions, picked)
    if not is_exact:
        st.caption(f"{picked} is not an NSE trading day; displaying nearest prior session `{row['date']}`.")

    comp = float(row["composite"])
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(_kpi_card("Session Date", str(row["date"]), "NSE Cash close"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Action", str(row["action"]), f"Rule: {row['rule']}"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Composite", f"{comp:+.3f}" if pd.notna(comp) else "NaN", "Equal-weight 5F mean"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Entry / Exit Thr", f"{entry_thr:+.2f} / {exit_thr:+.2f}", "Frozen 70th / 50th pct"), unsafe_allow_html=True)
    c5.markdown(_kpi_card("Close Price", _fmt_inr(float(row["close"]), 2), f"ATR14: ₹{float(row['atr14']):.2f}" if pd.notna(row["atr14"]) else "Warmup"), unsafe_allow_html=True)

    st.write("")
    st.info(f"**Logged Reason:** {row['reason']}")

    col_l, col_r = st.columns([1, 1.2])
    with col_l, st.container(border=True):
        st.plotly_chart(_render_factor_radar(row.to_dict(), f"5-Factor Fingerprint ({row['date']})", height=320), width="stretch")

    with col_r, st.container(border=True):
        scores_df = pd.DataFrame(
            [
                {"Factor": RADAR_FACTOR_LABELS[col], "Score": float(row[col]) if pd.notna(row[col]) else 0.0}
                for col in FACTOR_LABELS
            ]
        )
        fig = px.bar(
            scores_df,
            x="Score",
            y="Factor",
            orientation="h",
            range_x=[-1.85, 1.55],
            color="Score",
            color_continuous_scale=["#DC2626", "#E2E8F0", "#059669"],
            color_continuous_midpoint=0.0,
            text=scores_df["Score"].map(lambda v: f"{v:+.3f}"),
        )
        fig.add_vline(x=0.0, line_color="#94A3B8", line_width=1)
        fig.update_traces(textposition="outside", cliponaxis=False)
        _style_fig(fig, title=f"Factor Scores on {row['date']}", height=320, top_margin=52)
        fig.update_xaxes(tickvals=[-1, 0, 1], tickangle=0, title_text="Score [-1, +1]")
        fig.update_layout(coloraxis_showscale=False, yaxis_title="", margin={"t": 52, "b": 40, "l": 10, "r": 18})
        st.plotly_chart(fig, width="stretch")


def _build_monthly_heatmap(monthly_df: pd.DataFrame, eq_df: pd.DataFrame) -> go.Figure:
    """Create a segmented Jan-Dec + Annual return matrix heatmap with crisp tile gaps."""
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    piv = monthly_df.pivot(index="year", columns="month", values="return_pct") * 100.0
    piv = piv.reindex(columns=list(range(1, 13)))
    piv.columns = month_names

    # Add Annual return column computed cleanly from equity curve
    ann_vals = {}
    for yr, grp in eq_df["equity"].groupby(eq_df.index.year):
        prev = eq_df.loc[eq_df.index < grp.index[0], "equity"]
        base = float(prev.iloc[-1]) if not prev.empty else float(grp.iloc[0])
        ann_vals[int(yr)] = (float(grp.iloc[-1]) / base - 1.0) * 100.0 if base > 0 else 0.0
    piv["Annual"] = [ann_vals.get(int(y), 0.0) for y in piv.index]

    z = piv.to_numpy(dtype=float)
    text = [[f"{v:+.1f}%" if pd.notna(v) else "—" for v in row] for row in z]
    colorscale = [[0.0, "#B91C1C"], [0.35, "#FCA5A5"], [0.5, "#F8FAFC"], [0.65, "#6EE7B7"], [1.0, "#047857"]]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(piv.columns),
            y=[str(y) for y in piv.index],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 11, "family": "JetBrains Mono, monospace"},
            colorscale=colorscale,
            zmid=0.0,
            zmin=-5.0,
            zmax=5.0,
            xgap=4,
            ygap=4,
            showscale=True,
            colorbar={"title": "%", "thickness": 12, "len": 0.85},
            hovertemplate="Year %{y} · %{x}: <b>%{text}</b><extra></extra>",
        )
    )
    _style_fig(fig, title="Calendar Monthly & Annual Return Map (%)", height=max(290, 40 * len(piv)))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont={"family": "JetBrains Mono, monospace"})
    fig.update_xaxes(side="top", showgrid=False)
    return fig


def render_performance_page() -> None:
    """Chapter 3: Equity & Trade/Pause Overlay Map, Drawdown, Benchmarks, and Monthly Return Map."""
    _chapter_header(
        "Chapter 03 · Performance & Maps",
        "Equity Curve, Trade/Pause Overlay & Return Map",
        "Evaluated strictly on price returns (dividends excluded). Compare against 100% Buy & Hold, capital-matched Buy & Hold, and 1,000 random entries.",
    )
    label = st.pills("Evaluation Window", list(PERIOD_OPTIONS.keys()), default="Holdout (2024–2026)", key="perf_pills") or "Holdout (2024–2026)"
    pkey = PERIOD_OPTIONS[label]

    payload = load_json_output(f"{pkey}/summary.json")
    s = payload["summary"]
    b = payload["benchmarks"]
    boot = payload.get("bootstrap", {})
    pauses = payload["risk"].get("pause_events", [])

    eq_df = load_csv_output(f"{pkey}/equity_curve.csv", parse_dates=["date"]).set_index("date")
    trades_df = load_csv_output(f"{pkey}/trades.csv")
    annual_df = load_csv_output(f"{pkey}/annual_returns.csv")
    monthly_df = load_csv_output(f"{pkey}/monthly_returns.csv")

    if pkey == "holdout":
        st.info(
            f"**Both Buy & Hold Benchmarks Stated Side by Side:** Frozen Holdout (`{s['cagr']:.2%}` CAGR, `{s['max_drawdown']:.2%}` Max DD) "
            f"**beat `100%` Buy & Hold** (`{b['buy_and_hold']['cagr']:.2%}` CAGR, `{b['buy_and_hold']['max_drawdown']:.2%}` Max DD), "
            f"but **lost to `{s['avg_capital_invested_pct']:.1%}` capital-matched Buy & Hold** (`{b['buy_and_hold_scaled']['cagr']:.2%}` CAGR, "
            f"`{b['buy_and_hold_scaled']['max_drawdown']:.2%}` Max DD)."
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(_kpi_card("Final Equity", _fmt_inr(s["final_equity"]), f"0% cash · {s['total_return']:+.2%}", "pos" if s["total_return"] > 0 else "neg"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("CAGR (0% / 6% cash)", f"{s['cagr']:.2%}", f"With 6% cash: {s['cagr_with_cash']:+.2%}"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("Sharpe (rf=0% / 6%)", f"{s['sharpe_rf0']:+.2f}", f"rf=6%: {s['sharpe']:+.2f}"), unsafe_allow_html=True)
    k4.markdown(_kpi_card("Max Drawdown", f"{s['max_drawdown']:.2%}", f"With 6% cash: {s['max_drawdown_with_cash']:.2%}"), unsafe_allow_html=True)
    k5.markdown(_kpi_card("Capital & Trades", f"{s['avg_capital_invested_pct']:.1%} cap", f"{s['trade_count']} trades · {s['win_rate']:.0%} win"), unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity"], name="System (0% cash)", line={"width": 2.6, "color": "#1D4ED8"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity_with_cash"], name="System (6% cash)", line={"width": 1.9, "dash": "dot", "color": "#0284C7"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_equity"], name="B&H (100%)", line={"width": 1.5, "color": "#64748B"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_scaled_equity"], name=f"B&H ({s['avg_capital_invested_pct']:.1%} cap)", line={"width": 1.8, "dash": "dash", "color": "#D97706"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["sma200_equity"], name="SMA200", line={"width": 1.3, "color": "#94A3B8"}))

        if not trades_df.empty:
            wins = trades_df[trades_df["net_pnl"] > 0]
            losses = trades_df[trades_df["net_pnl"] <= 0]
            w_dt = pd.to_datetime(wins["exit_date"])
            l_dt = pd.to_datetime(losses["exit_date"])
            fig_eq.add_trace(go.Scatter(x=w_dt, y=eq_df["equity"].reindex(w_dt).values, mode="markers", name="Win Exit", marker={"symbol": "triangle-up", "size": 8, "color": "#059669"}))
            fig_eq.add_trace(go.Scatter(x=l_dt, y=eq_df["equity"].reindex(l_dt).values, mode="markers", name="Loss Exit", marker={"symbol": "triangle-down", "size": 8, "color": "#DC2626"}))

        for pev in pauses:
            p_dt = pd.Timestamp(pev["date"])
            if p_dt in eq_df.index:
                fig_eq.add_vline(x=p_dt, line_color="#DC2626", line_dash="dash", line_width=1.4)
                fig_eq.add_annotation(x=p_dt, y=float(eq_df.loc[p_dt, "equity"]), text=f"8% Pause ({pev['date']})", showarrow=True, arrowhead=2, ax=0, ay=-32, bgcolor="#FEE2E2", bordercolor="#DC2626", font={"size": 10.5, "color": "#991B1B"})

        _style_fig(fig_eq, title=f"Equity Curve with Trade & Drawdown-Pause Events — {label}", height=430, unified_hover=True, top_margin=92)
        fig_eq.update_yaxes(title_text="Portfolio Equity (₹)")
        st.plotly_chart(fig_eq, width="stretch")

        dd = eq_df["equity"] / eq_df["equity"].cummax() - 1.0
        fig_dd = go.Figure(go.Scatter(x=dd.index, y=dd * 100.0, fill="tozeroy", fillcolor="rgba(220, 38, 38, 0.12)", name="System Drawdown %", line={"color": "#DC2626", "width": 2}))
        _style_fig(fig_dd, title="Underwater Drawdown Curve (%)", height=220, unified_hover=True, top_margin=52)
        fig_dd.update_yaxes(title_text="Drawdown (%)")
        st.plotly_chart(fig_dd, width="stretch")

    col_a, col_b = st.columns([1.25, 1])
    with col_a, st.container(border=True):
        st.markdown("**Benchmarks & Random-Entry Null Test**")
        bench_rows = [
            {"Strategy": "System (0% idle cash)", "CAGR": f"{s['cagr']:.2%}", "Sharpe (6%)": f"{s['sharpe']:.2f}", "Max DD": f"{s['max_drawdown']:.2%}", "Exposure": f"{s['exposure']:.1%} days / {s['avg_capital_invested_pct']:.1%} cap"},
            {"Strategy": "System (6% idle cash)", "CAGR": f"{s['cagr_with_cash']:.2%}", "Sharpe (6%)": f"{s['sharpe_with_cash']:.2f}", "Max DD": f"{s['max_drawdown_with_cash']:.2%}", "Exposure": f"{s['exposure']:.1%} days / {s['avg_capital_invested_pct']:.1%} cap"},
        ]
        for k in ("buy_and_hold", "buy_and_hold_scaled", "sma200"):
            if k in b:
                bk = b[k]
                bench_rows.append({"Strategy": bk["name"], "CAGR": f"{bk['cagr']:.2%}", "Sharpe (6%)": f"{bk['sharpe']:.2f}", "Max DD": f"{bk['max_drawdown']:.2%}", "Exposure": f"{bk['exposure']:.1%}"})
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        if "random_entry" in b:
            re = b["random_entry"]
            st.caption(
                f"1,000 Full-Rule Random Entries: CAGR median {re['median_cagr']:.2%} (sys {re['system_cagr_percentile']:.1f}%ile); "
                f"Sharpe(6%) median {re['median_sharpe']:.2f} (sys {re['system_sharpe_percentile']:.1f}%ile). "
                f"Caveat: random runs averaged {re['mean_random_trades']:.1f} trades vs system's {s['trade_count']} trades, so turnover is not matched."
            )
        if boot:
            st.caption(f"Block-Bootstrap 90% CI: CAGR [{boot['cagr_p05']:.2%}, {boot['cagr_p95']:.2%}] · Sharpe(6%) [{boot['sharpe_p05']:.2f}, {boot['sharpe_p95']:.2f}].")

    with col_b, st.container(border=True):
        st.markdown("**Calendar Annual Returns**")
        ann_disp = annual_df.copy()
        ann_disp["return_pct"] = ann_disp["return_pct"].map(lambda v: f"{v:+.2%}")
        ann_disp["max_drawdown"] = ann_disp["max_drawdown"].map(lambda v: f"{v:.2%}")
        st.dataframe(ann_disp, width="stretch", hide_index=True)

    if not monthly_df.empty:
        with st.container(border=True):
            st.plotly_chart(_build_monthly_heatmap(monthly_df, eq_df), width="stretch")


def render_trades_page() -> None:
    """Chapter 4: Interactive Trade Distribution Map (Hold Days vs Net PnL) + Filterable Ledger."""
    _chapter_header(
        "Chapter 04 · Trade Analytics & Ledger",
        "Trade Distribution Map & Execution Log",
        "Visualize every completed trade's holding period vs realized PnL by exit rule, and filter the full CSV ledger.",
    )
    pkey = st.pills("Period", ["holdout", "validation", "train", "full"], default="holdout", key="trades_pills") or "holdout"
    trades = load_csv_output(f"{pkey}/trades.csv")
    if trades.empty:
        st.warning("No trades in this period.")
        return

    with st.container(border=True):
        c1, c2 = st.columns(2)
        rules = ["All"] + sorted(trades["exit_rule"].dropna().unique().tolist())
        sel_rule = c1.selectbox("Exit Rule", rules)
        outcome = c2.selectbox("Outcome", ["All", "Winners", "Losers"])

        filtered = trades.copy()
        if sel_rule != "All":
            filtered = filtered[filtered["exit_rule"] == sel_rule]
        if outcome == "Winners":
            filtered = filtered[filtered["net_pnl"] > 0]
        elif outcome == "Losers":
            filtered = filtered[filtered["net_pnl"] <= 0]

        m1, m2, m3 = st.columns(3)
        m1.markdown(_kpi_card("Trades Shown", f"{len(filtered)}", f"Out of {len(trades)} total"), unsafe_allow_html=True)
        m2.markdown(_kpi_card("Win Rate", f"{(filtered['net_pnl'] > 0).mean():.1%}" if len(filtered) else "0.0%", "After STT, fees & slippage"), unsafe_allow_html=True)
        net_sum = float(filtered["net_pnl"].sum())
        m3.markdown(_kpi_card("Filtered Net PnL", _fmt_inr(net_sum, 2), "Realized PnL", "pos" if net_sum > 0 else "neg"), unsafe_allow_html=True)

        if not filtered.empty:
            st.write("")
            fig_sc = px.scatter(
                filtered,
                x="hold_days",
                y="net_pnl",
                color="exit_rule",
                hover_data=["entry_date", "exit_date", "shares", "return_pct", "costs"],
                color_discrete_sequence=["#2563EB", "#DC2626", "#D97706", "#059669", "#7C3AED"],
            )
            fig_sc.add_hline(y=0.0, line_color="#94A3B8", line_dash="dot")
            _style_fig(fig_sc, title="Trade Outcome Map (Hold Days vs. Realized Net PnL ₹)", height=310)
            fig_sc.update_xaxes(title_text="Holding Days")
            fig_sc.update_yaxes(title_text="Net PnL (₹)")
            st.plotly_chart(fig_sc, width="stretch")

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
    """Chapter 5: Gross-to-Net Waterfall Chart showing statutory delivery STT vs slippage drag."""
    _chapter_header(
        "Chapter 05 · Cost Bridge Waterfall",
        "Gross PnL → Statutory Costs → Slippage → Net PnL",
        "Single-stock delivery pays 0.1% STT on BOTH buy and sell plus stamp duty, NSE/SEBI fees, 18% GST, ₹16 DP fee, and 0.05%/side slippage.",
    )
    pkey = st.pills("Period", ["full", "holdout", "validation", "train"], default="full", key="costs_pills") or "full"
    trades = load_csv_output(f"{pkey}/trades.csv")
    stats = compute_cost_breakdown_from_trades(trades)

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Raw Gross PnL", _fmt_inr(stats["gross_pnl"]), "Before fees & slippage", "pos" if stats["gross_pnl"] > 0 else "neg"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Statutory Charges", _fmt_inr(stats["explicit_costs"]), "0.1% B+S STT · stamp · GST · DP"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Slippage Cost", _fmt_inr(stats["slippage_costs"]), "0.05% per side on fills"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Realized Net PnL", _fmt_inr(stats["net_pnl"]), f"Total drag: {_fmt_inr(stats['total_costs'])}", "pos" if stats["net_pnl"] > 0 else "neg"), unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["relative", "relative", "relative", "total"],
                x=["Raw Gross PnL", "Explicit Statutory Costs", "Execution Slippage", "Realized Net PnL"],
                y=[stats["gross_pnl"], -stats["explicit_costs"], -stats["slippage_costs"], stats["net_pnl"]],
                text=[
                    _fmt_inr(stats["gross_pnl"]),
                    f"-{_fmt_inr(stats['explicit_costs'])}",
                    f"-{_fmt_inr(stats['slippage_costs'])}",
                    _fmt_inr(stats["net_pnl"]),
                ],
                textposition="outside",
                cliponaxis=False,
                connector={"line": {"color": "#CBD5E1", "width": 1.5, "dash": "dot"}},
                increasing={"marker": {"color": "#059669"}},
                decreasing={"marker": {"color": "#D97706"}},
                totals={"marker": {"color": "#DC2626" if stats["net_pnl"] < 0 else "#1D4ED8"}},
            )
        )
        _style_fig(fig_wf, title=f"Gross-to-Net PnL Cost Waterfall ({pkey})", height=420, top_margin=68)
        fig_wf.update_yaxes(title_text="Amount (₹)")
        st.plotly_chart(fig_wf, width="stretch")


def render_factors_page() -> None:
    """Chapter 6: Own Factor (NSE Delivery Conviction) Story + 3-Period Factor Impact Map."""
    _chapter_header(
        "Chapter 06 · Factor Scorecard & Maps",
        "NSE Delivery Conviction (F5) & Three-Period Attribution",
        "F5 uses 3,938 days of official NSE delivery percentage. It helped strongly in Validation (+1.72pp CAGR / +1.16 Sharpe) and hurt slightly in Train & Holdout.",
    )
    st.info(
        "**Honest Training & Ablation Takeaway:** On `2012–2021` training data, the composite score was weak and slightly negative (`rho = -0.102`, `2/10` positive years). "
        "Across periods, **Trend helped in `3/3`**, Relative Strength, Market Fear, and Pullback in **`2/3`**, and **Delivery Conviction (`F5`) in `1/3` (Validation only)**."
    )

    score_rows: dict[str, dict[str, Any]] = {}
    sh_mat: dict[str, list[float]] = {}
    cagr_mat: dict[str, list[float]] = {}
    periods_order = [("train", "Train (2012–2021)"), ("validation", "Validation (2022–2023)"), ("holdout", "Holdout (2024–2026)")]
    for pkey, plabel in periods_order:
        ab = load_csv_output(f"{pkey}/ablation.csv")
        base_c = float(ab.loc[ab["dropped_factor"].isna(), "cagr"].iloc[0])
        base_s = float(ab.loc[ab["dropped_factor"].isna(), "sharpe"].iloc[0])
        for _, r in ab[ab["dropped_factor"].notna()].iterrows():
            fcol = str(r["dropped_factor"])
            dc = (base_c - float(r["cagr"])) * 100.0
            ds = base_s - float(r["sharpe"])
            rec = score_rows.setdefault(fcol, {"Factor": FACTOR_LABELS.get(fcol, fcol), "helped": 0})
            rec[f"{plabel}"] = f"{dc:+.2f}pp / {ds:+.2f}"
            if ds > 0:
                rec["helped"] += 1
            sh_mat.setdefault(fcol, []).append(ds)
            cagr_mat.setdefault(fcol, []).append(dc)

    with st.container(border=True):
        st.markdown("**Factor Scorecard (`outputs/*/ablation.csv` · Added = Baseline − Without)**")
        sc_df = pd.DataFrame(
            [
                {
                    "Factor": v["Factor"],
                    "Train (2012–2021)": v["Train (2012–2021)"],
                    "Validation (2022–2023)": v["Validation (2022–2023)"],
                    "Holdout (2024–2026)": v["Holdout (2024–2026)"],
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

    c_top1, c_top2 = st.columns(2)
    with c_top1, st.container(border=True):
        f_keys = list(score_rows.keys())
        z_sh = [sh_mat[k] for k in f_keys]
        txt_sh = [[f"<b>{sh_mat[k][i]:+.2f} Sh</b><br>{cagr_mat[k][i]:+.2f}pp" for i in range(3)] for k in f_keys]
        fig_imp = go.Figure(
            go.Heatmap(
                z=z_sh,
                x=["Train", "Validation", "Holdout"],
                y=[SHORT_FACTOR_LABELS[k] for k in f_keys],
                text=txt_sh,
                texttemplate="%{text}",
                textfont={"size": 10.5, "family": "JetBrains Mono, monospace"},
                colorscale=[[0.0, "#B91C1C"], [0.5, "#F8FAFC"], [1.0, "#059669"]],
                zmid=0.0,
                xgap=4,
                ygap=4,
                showscale=False,
            )
        )
        _style_fig(fig_imp, title="Factor Added Sharpe & CAGR Map (Green = Helped)", height=320, top_margin=64)
        fig_imp.update_yaxes(autorange="reversed")
        fig_imp.update_xaxes(side="top")
        st.plotly_chart(fig_imp, width="stretch")

    with c_top2, st.container(border=True):
        fig_corr = go.Figure(
            go.Heatmap(
                z=ft_corr.to_numpy(),
                x=[RADAR_FACTOR_LABELS.get(c, c) for c in ft_corr.columns],
                y=[SHORT_FACTOR_LABELS.get(c, c) for c in ft_corr.index],
                text=[[f"{v:+.2f}" for v in row] for row in ft_corr.to_numpy()],
                texttemplate="%{text}",
                textfont={"size": 11, "family": "JetBrains Mono, monospace"},
                colorscale=[[0.0, "#1D4ED8"], [0.5, "#F8FAFC"], [1.0, "#DC2626"]],
                zmin=-1.0,
                zmax=1.0,
                xgap=4,
                ygap=4,
                showscale=False,
            )
        )
        _style_fig(fig_corr, title="Training Factor Correlation Map (Near-Zero Overlap)", height=320, top_margin=64)
        fig_corr.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_corr, width="stretch")

    c_bot1, c_bot2 = st.columns([0.95, 1.15])
    with c_bot1, st.container(border=True):
        f5_b = ft_buckets[ft_buckets["factor"] == "f5_delivery"]
        if not f5_b.empty:
            fig_f5 = px.bar(
                f5_b,
                x="bucket",
                y="mean_5d_return",
                color="mean_5d_return",
                color_continuous_scale=["#DC2626", "#E2E8F0", "#059669"],
                color_continuous_midpoint=0.0,
                text=(f5_b["mean_5d_return"] * 100.0).map(lambda v: f"{v:+.2f}%"),
            )
            fig_f5.update_traces(textposition="outside", cliponaxis=False)
            _style_fig(fig_f5, title="F5 Delivery Quintile Returns (Train 5d)", height=300, top_margin=56)
            fig_f5.update_layout(coloraxis_showscale=False, xaxis_title="", margin={"t": 56, "b": 28, "l": 16, "r": 16})
            st.plotly_chart(fig_f5, width="stretch")

    with c_bot2, st.container(border=True):
        st.markdown("**Training Standalone Diagnostics (`2012–2021`, 5d Return)**")
        ft_disp = pd.DataFrame(
            [
                {
                    "Factor": SHORT_FACTOR_LABELS.get(str(row["factor"]), "Composite" if row["factor"] == "composite" else str(row["factor"])),
                    "Daily ρ": f"{float(row['spearman_daily']):+.3f}",
                    "5d ρ": f"{float(row['spearman_nonoverlap_5d']):+.3f}",
                    "5d p": f"{float(row['p_nonoverlap_5d']):.3f}",
                    "90% CI": f"[{float(row['ci90_low']):+.2f}, {float(row['ci90_high']):+.2f}]",
                    "Pos Yrs": f"{int(row['years_positive'])}/{int(row['years_total'])}",
                    "Weak": "Yes" if bool(row["weak_on_train"]) else "No",
                }
                for _, row in ft_summary.iterrows()
            ]
        )
        st.dataframe(ft_disp, width="stretch", hide_index=True)


def render_risk_page() -> None:
    """Chapter 7: Hard risk controls firing on real dates + slippage stress tests."""
    _chapter_header(
        "Chapter 07 · Risk Governance",
        "Limits, Real Firing Dates & Slippage Stress",
        "30% equity cap, 2×ATR14 stops, and 8% pauses capped 15-year continuous Max DD to -9.99% (vs -45.09% Buy & Hold).",
    )
    pkey = st.pills("Period", ["holdout", "validation", "train", "full"], default="holdout", key="risk_pills") or "holdout"
    payload = load_json_output(f"{pkey}/summary.json")
    r = payload["risk"]
    stress_df = load_csv_output(f"{pkey}/stress_tests.csv")
    trades_df = load_csv_output(f"{pkey}/trades.csv")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("8% Drawdown Pauses", f"{r['pause_count']}", "20-day exit + half-size"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("10% Permanent Stop", "TRIGGERED" if r["permanent_stop_triggered"] else "Not Triggered", "vs ₹10,00,000 start"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Worst Trade (%)", f"{r['worst_trade_pct']:.2%}", "Net of STT & slippage"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Worst Trade (₹)", _fmt_inr(r["worst_trade_inr"]), "Bounded by 30% cap"), unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        st.markdown("**Real Dates Where the 8% Drawdown Pause Fired**")
        if r["pause_events"]:
            for ev in r["pause_events"]:
                st.warning(
                    f"**Pause Fired on `{ev['date']}`:** Equity fell to {_fmt_inr(ev['equity'])} from peak {_fmt_inr(ev['peak_equity'])} "
                    f"({ev['dd_from_peak']:.2%}). System exited, blocked new entries for 20 days, and halved sizing (15% cap / 0.5% risk)."
                )
        else:
            st.info("No 8% drawdown pause triggered in this sub-period.")

        st.caption(
            "Pre-cost 1.00% risk budget held across all entries; net loss exceeded 1.00% of equity at entry (up to -1.08%) on 7/30 Holdout trades "
            "because equity delivery charges + slippage add ~0.05–0.08% equity cost on exit."
        )

    if not trades_df.empty:
        risk_exits = trades_df[trades_df["exit_rule"].isin(["ATR_STOP", "DRAWDOWN_PAUSE_EXIT", "TIME_EXIT_20D", "PERMANENT_STOP"])]
        if not risk_exits.empty:
            with st.container(border=True):
                st.markdown("**Risk-Triggered Trade Exits**")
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
        "Chapter 08 · Exploratory Sandbox",
        "What-If Risk Sensitivity",
        "In-memory sensitivity test on a copied config.yaml. Writes zero files and leaves official frozen results untouched.",
    )
    st.warning("**Exploratory Only:** Runs in memory on copied settings without modifying saved outputs or frozen tags.")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        period = c1.selectbox("Period", ["holdout", "validation", "train", "full"], index=0, key="whatif_period")
        cap_pct = c2.slider("Position Cap (% Equity)", min_value=5, max_value=100, value=30, step=5)
        atr_mult = c3.slider("ATR Stop Multiple", min_value=1.0, max_value=5.0, value=2.0, step=0.5)

        exp_res = run_exploratory_what_if(cap_pct / 100.0, atr_mult, period=period)
        base_summary = load_json_output(f"{period}/summary.json")["summary"]
        base_eq = load_csv_output(f"{period}/equity_curve.csv", parse_dates=["date"]).set_index("date")["equity"]

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(_kpi_card("Exploratory Equity", _fmt_inr(exp_res["final_equity"]), f"Frozen: {_fmt_inr(base_summary['final_equity'])}"), unsafe_allow_html=True)
        m2.markdown(_kpi_card("Exploratory CAGR", f"{exp_res['cagr']:.2%}", f"Diff: {exp_res['cagr'] - base_summary['cagr']:+.2%}"), unsafe_allow_html=True)
        m3.markdown(_kpi_card("Exploratory Max DD", f"{exp_res['max_drawdown']:.2%}", f"Diff: {exp_res['max_drawdown'] - base_summary['max_drawdown']:+.2%}"), unsafe_allow_html=True)
        m4.markdown(_kpi_card("Trades (Win%)", f"{exp_res['trade_count']} ({exp_res['win_rate']:.1%})", "Exploratory trades"), unsafe_allow_html=True)

        st.write("")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=base_eq.index, y=base_eq, name="Frozen Baseline (30% cap, 2.0×ATR)", line={"width": 2.3, "color": "#1D4ED8"}))
        fig.add_trace(go.Scatter(x=exp_res["equity"].index, y=exp_res["equity"], name=f"Exploratory ({cap_pct}% cap, {atr_mult:.1f}×ATR)", line={"width": 2.3, "dash": "dash", "color": "#059669"}))
        _style_fig(fig, title=f"Exploratory Equity Curve Comparison ({period})", height=360, unified_hover=True)
        fig.update_yaxes(title_text="Equity (₹)")
        st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.set_page_config(page_title="QUORUM · RELIANCE.NS 5-Factor System", layout="wide")
    _inject_theme_css()

    st.sidebar.markdown(
        f"<div class='brand-lockup'>"
        f"{_quorum_logo_svg(36)}"
        f"<div><div class='brand-name'>QUORUM</div>"
        f"<div class='brand-sub'>5-Factor Trading System</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )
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
    choice = st.sidebar.radio(
        "Navigation",
        list(pages.keys()),
        index=0,
        format_func=lambda k: NAV_ICONS.get(k, k),
        label_visibility="collapsed",
    )
    st.sidebar.markdown(
        "<div class='sidebar-spec-card'>"
        "<b>Asset:</b> RELIANCE.NS (NSE)<br>"
        "<b>History:</b> 2012–2026 (Daily)<br>"
        "<b>Thresholds:</b> +0.159 / +0.020<br>"
        "<b>Risk:</b> 1% / 30% cap · 2×ATR14<br>"
        "<b>Frozen Tag:</b> <code>ad525e8</code>"
        "</div>",
        unsafe_allow_html=True,
    )
    try:
        _render_top_bar()
        pages[choice]()
    except MissingOutputsError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
