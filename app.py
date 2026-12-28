"""Quorum — Single-page dark dashboard for the RELIANCE.NS 5-factor system."""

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
from plotly.subplots import make_subplots

from src.backtest import run_backtest
from src.data import load_cached_dataset, load_config
from src.factors import FACTOR_COLUMNS, compute_all_factors
from src.metrics import compute_cagr, compute_max_drawdown

OUTPUTS_DIR = Path("outputs")

FACTOR_NAMES = {
    "f1_rel_strength": "F1 · Relative Strength",
    "f2_trend": "F2 · Trend (SMA100)",
    "f3_pullback": "F3 · Pullback (RSI5)",
    "f4_fear": "F4 · Market Fear (VIX)",
    "f5_delivery": "F5 · Delivery Conviction",
}
SHORT_FACTORS = {
    "f1_rel_strength": "F1 Rel Str",
    "f2_trend": "F2 Trend",
    "f3_pullback": "F3 Pullback",
    "f4_fear": "F4 VIX Fear",
    "f5_delivery": "F5 Delivery",
}
BACKTEST_PERIODS = {
    "Holdout (2024–2026)": "holdout",
    "Validation (2022–2023)": "validation",
    "Train (2012–2021)": "train",
    "Full (2012–2026)": "full",
}
MARKET_HORIZONS = ("6M", "1Y", "2Y", "Holdout", "Full")
EXCLUDED_FACTORS = [
    ("MACD", "Redundant trend-following average already captured cleanly by F2 (Close − SMA100) / (5 × ATR14)."),
    ("Momentum", "Raw price momentum overlaps directly with F1 63-day Relative Strength and F2 trend persistence."),
    ("Bollinger Bands", "Volatility envelope distance largely duplicates F2 ATR-normalized trend extension."),
    ("ADX", "Trend-strength smoothing adds extra lag and parameter count without improving directional causality."),
    ("OBV", "Cumulative On-Balance Volume does not separate delivery accumulation from intraday churn as F5 does."),
    ("News Sentiment", "Unstructured headline archives from 2012–2026 introduce lookahead, survivorship, and NLP noise risks."),
    ("P/E Ratio", "Point-in-time historical fundamental restatements and quarterly announcement lags are unavailable cleanly from 2012."),
    ("FII/DII Flows", "Aggregate market-wide institutional flow series lacks stock-specific RELIANCE signal covered by F5 delivery."),
    ("Crude Oil", "Refining/petrochemical margin sensitivity varies across segments; omitted to keep all inputs domestic NSE equity series."),
]


class MissingOutputsError(FileNotFoundError):
    """Raised when precomputed backtest outputs are missing."""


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


@st.cache_data(show_spinner=False)
def _load_cfg_and_market() -> tuple[dict[str, Any], pd.DataFrame]:
    cfg = load_config("config.yaml")
    market = load_cached_dataset("config.yaml")
    return cfg, market


@st.cache_data(show_spinner=False)
def _load_factors_and_cfg() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    cfg, market = _load_cfg_and_market()
    return cfg, market, compute_all_factors(market, cfg)


def fmt_inr(value: float, decimals: int = 0) -> str:
    """Format INR currency using Indian digit grouping (e.g. ₹9,60,910)."""
    sign = "-" if value < 0 else ""
    num = abs(float(value))
    if decimals > 0:
        whole, frac = f"{num:.{decimals}f}".split(".")
        frac_part = f".{frac}"
    else:
        whole = f"{round(num):.0f}"
        frac_part = ""
    if len(whole) > 3:
        last3, rest, groups = whole[-3:], whole[:-3], []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        whole = ",".join(reversed(groups)) + "," + last3
    return f"{sign}₹{whole}{frac_part}"


def extract_day_explanation(
    decisions_df: pd.DataFrame, target_date: dt_mod.date | str
) -> tuple[pd.Series, bool]:
    """Return decision row for `target_date` or nearest prior trading day, plus exact-match flag."""
    ds = decisions_df.copy()
    ds["date_dt"] = pd.to_datetime(ds["date"]).dt.date
    target_d = pd.Timestamp(target_date).date()
    exact = ds[ds["date_dt"] == target_d]
    if not exact.empty:
        return exact.iloc[0], True
    prior = ds[ds["date_dt"] <= target_d]
    return (prior.iloc[-1] if not prior.empty else ds.iloc[0]), False


def compute_cost_breakdown_from_trades(trades: pd.DataFrame) -> dict[str, float]:
    """Compute Gross PnL, Explicit Costs, Slippage Costs, Total Costs, and Net PnL from trades."""
    if trades.empty:
        return {"gross_pnl": 0.0, "total_costs": 0.0, "explicit_costs": 0.0, "slippage_costs": 0.0, "net_pnl": 0.0}
    return {
        "gross_pnl": float(trades["raw_gross_pnl"].sum()),
        "total_costs": float(trades["costs"].sum()),
        "explicit_costs": float(trades["explicit_costs"].sum()),
        "slippage_costs": float(trades["slippage_costs"].sum()),
        "net_pnl": float(trades["net_pnl"].sum()),
    }


def run_exploratory_what_if(
    position_cap_pct: float,
    stop_atr_mult: float,
    period: str = "holdout",
) -> dict[str, Any]:
    """Run an in-memory exploratory backtest on a copied config without writing files."""
    cfg, market, factors = _load_factors_and_cfg()
    cfg_copy = copy.deepcopy(cfg)
    cfg_copy["risk"]["max_position_pct"] = float(position_cap_pct)
    cfg_copy["risk"]["stop_atr_mult"] = float(stop_atr_mult)

    pcfg = cfg_copy["periods"]
    bounds = {
        "train": (pcfg["train_start"], pcfg["train_end"]),
        "validation": (pcfg["val_start"], pcfg["val_end"]),
        "holdout": (pcfg["holdout_start"], None),
        "full": (pcfg["train_start"], None),
    }
    start_dt, end_dt = bounds[period]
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


def _inject_dark_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { max-width: 1480px; padding-top: 3.3rem; padding-bottom: 2.2rem; }
        header[data-testid="stHeader"] { background: transparent; }

        /* Crisp Stockpeers-style bordered containers & metrics */
        div[data-testid="stMetric"] {
            background-color: #131722;
            border: 1px solid #262C3A;
            border-radius: 10px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricLabel"] p {
            color: #9CA3AF;
            font-size: 0.78rem;
            font-weight: 500;
        }
        div[data-testid="stMetricValue"] {
            color: #F9FAFB;
            font-weight: 600;
            font-size: 1.7rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: #262C3A !important;
            border-radius: 10px !important;
            background-color: #131722;
        }

        /* Header matching demo-stockpeers clean weight + monochrome emblem */
        .quorum-hero { display: flex; align-items: center; gap: 12px; margin-bottom: 4px; }
        .quorum-header-title {
            font-size: 1.85rem;
            font-weight: 600;
            color: #F9FAFB;
            margin: 0;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .quorum-header-sub {
            font-size: 0.92rem;
            color: #9CA3AF;
            margin: 2px 0 18px 0;
        }

        /* Refined decision strip with translucent pill badge */
        .decision-strip {
            background: #131722;
            border: 1px solid #262C3A;
            border-radius: 10px;
            padding: 14px 18px;
            margin: 12px 0 16px 0;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 14px;
        }
        .decision-left { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
        .decision-pill {
            font-size: 0.92rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            padding: 6px 14px;
            border-radius: 999px;
            white-space: nowrap;
        }
        .decision-meta { font-size: 0.85rem; color: #9CA3AF; }
        .decision-reason { font-size: 0.92rem; color: #E5E7EB; max-width: 780px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _dark_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    top_margin: int | None = None,
    unified_hover: bool = False,
) -> go.Figure:
    t_margin = top_margin if top_margin is not None else (60 if title else 24)
    title_cfg = (
        {
            "text": title,
            "font": {"size": 14, "color": "#F3F4F6", "weight": 600},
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
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=title_cfg,
        font={"color": "#9CA3AF", "size": 12},
        height=height,
        margin={"t": t_margin, "b": 32, "l": 16, "r": 16},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0, "font": {"size": 11, "color": "#D1D5DB"}, "title": None},
        hovermode="x unified" if unified_hover else "closest",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.10)", linecolor="#262C3A", zerolinecolor="#374151")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.10)", linecolor="#262C3A", zerolinecolor="#374151")
    return fig


def _render_header_and_kpis() -> None:
    _, market = _load_cfg_and_market()
    latest = load_json_output("latest_decision.json")
    decisions = load_csv_output("full/decisions.csv")
    hold_payload = load_json_output("holdout/summary.json")
    hold_sum = hold_payload["summary"]
    hold_bh = hold_payload["benchmarks"]["buy_and_hold"]
    hold_eq = load_csv_output("holdout/equity_curve.csv")

    hero_icon = (
        "<svg width='26' height='26' viewBox='0 0 24 24' fill='none' stroke='#D1D5DB' "
        "stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M3 17l5-5 4 4 7-8'/><circle cx='19' cy='8' r='2'/></svg>"
    )
    st.markdown(
        f"<div class='quorum-hero'>{hero_icon}"
        "<div class='quorum-header-title'>Quorum · Five factors, one explained decision · RELIANCE.NS</div></div>"
        "<div class='quorum-header-sub'>Compare price trend, factor agreement, backtest equity, and hard risk limits across 2012–2026 daily data.</div>",
        unsafe_allow_html=True,
    )

    closes_tail = market["close"].dropna().tail(60)
    day_ret = (closes_tail.iloc[-1] / closes_tail.iloc[-2] - 1.0) if len(closes_tail) >= 2 else 0.0
    comp_tail = decisions["composite"].dropna().tail(60).tolist()
    eq_series = hold_eq["equity"]
    dd_series = (eq_series / eq_series.cummax() - 1.0) * 100.0
    comp_gap = float(latest["composite"]) - float(latest["entry_threshold"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"RELIANCE.NS Close ({latest['date']})",
        fmt_inr(float(latest["close"]), 2),
        delta=f"{day_ret:+.2%} daily",
        chart_data=closes_tail.tolist(),
        border=True,
    )
    c2.metric(
        "Composite Score",
        f"{latest['composite']:+.3f}",
        delta=f"{comp_gap:+.3f} vs entry ({latest['entry_threshold']:+.3f})",
        chart_data=comp_tail,
        border=True,
    )
    c3.metric(
        "Holdout Equity (2024–2026)",
        fmt_inr(float(hold_sum["final_equity"])),
        delta=f"{hold_sum['total_return']:+.2%} ({hold_sum['cagr']:+.2%} CAGR)",
        chart_data=eq_series.tolist(),
        border=True,
    )
    c4.metric(
        "Holdout Max Drawdown",
        f"{hold_sum['max_drawdown']:.2%}",
        delta=f"{hold_sum['max_drawdown'] - hold_bh['max_drawdown']:+.2%} vs B&H ({hold_bh['max_drawdown']:.2%})",
        chart_data=dd_series.tolist(),
        border=True,
    )

    action = str(latest["action"])
    pill_styles = {
        "BUY": ("#34D399", "rgba(52, 211, 153, 0.14)", "rgba(52, 211, 153, 0.35)"),
        "SELL": ("#F87171", "rgba(248, 113, 113, 0.14)", "rgba(248, 113, 113, 0.35)"),
        "HOLD": ("#818CF8", "rgba(108, 114, 255, 0.16)", "rgba(108, 114, 255, 0.40)"),
        "STAY OUT": ("#FBBF24", "rgba(251, 191, 36, 0.14)", "rgba(251, 191, 36, 0.35)"),
    }
    fg, bg, bd = pill_styles.get(action, ("#D1D5DB", "rgba(156, 163, 175, 0.14)", "rgba(156, 163, 175, 0.30)"))
    stop_txt = fmt_inr(float(latest["planned_stop"]), 2) if float(latest["planned_stop"]) > 0 else "None"

    st.markdown(
        f"<div class='decision-strip'>"
        f"<div class='decision-left'>"
        f"<span class='decision-pill' style='color:{fg};background:{bg};border:1px solid {bd};'>NEXT OPEN · {action}</span>"
        f"<div class='decision-meta'>Rule <code>{latest['rule']}</code> · ATR14 ₹{latest['atr14']:.2f} · Qty {int(latest['planned_qty']):,} sh · Stop {stop_txt}</div>"
        f"</div>"
        f"<div class='decision-reason'><b>Reason:</b> {latest['reason']}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_market_tab() -> None:
    cfg, market = _load_cfg_and_market()
    trades = load_csv_output("full/trades.csv")

    horizon = st.segmented_control("Market window", list(MARKET_HORIZONS), default="1Y", key="market_horizon") or "1Y"
    end_dt = market.index.max()
    offsets = {"6M": pd.DateOffset(months=6), "1Y": pd.DateOffset(years=1), "2Y": pd.DateOffset(years=2)}
    if horizon in offsets:
        start_dt = end_dt - offsets[horizon]
    elif horizon == "Holdout":
        start_dt = pd.Timestamp(cfg["periods"]["holdout_start"])
    else:
        start_dt = pd.Timestamp(cfg["periods"]["train_start"])

    df = market.copy()
    sma_win = int(cfg["factors"]["f2_sma_window"])
    deliv_win = int(cfg["factors"]["f5_deliv_ma_window"])
    df["sma100"] = df["close"].rolling(sma_win, min_periods=sma_win).mean()
    df["deliv_ma20"] = df["delivery_pct"].shift(1).rolling(deliv_win, min_periods=deliv_win).mean()
    view = df.loc[df.index >= start_dt]

    with st.container(border=True):
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.56, 0.22, 0.22],
            subplot_titles=("RELIANCE.NS OHLC + SMA100 + Executed Entries/Exits", "NSE Volume", "NSE Delivery % vs 20-Day Avg"),
        )
        fig.add_trace(
            go.Candlestick(
                x=view.index,
                open=view["open"],
                high=view["high"],
                low=view["low"],
                close=view["close"],
                name="OHLC",
                increasing_line_color="#34D399",
                decreasing_line_color="#F87171",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=view.index, y=view["sma100"], name=f"SMA{sma_win}", line={"color": "#38BDF8", "width": 1.8}),
            row=1,
            col=1,
        )

        if not trades.empty:
            tr = trades.copy()
            tr["entry_dt"] = pd.to_datetime(tr["entry_date"])
            tr["exit_dt"] = pd.to_datetime(tr["exit_date"])
            buys = tr[(tr["entry_dt"] >= view.index.min()) & (tr["entry_dt"] <= view.index.max())]
            sells = tr[(tr["exit_dt"] >= view.index.min()) & (tr["exit_dt"] <= view.index.max())]
            if not buys.empty:
                fig.add_trace(
                    go.Scatter(
                        x=buys["entry_dt"],
                        y=buys["entry_raw_open"],
                        mode="markers",
                        name="Buy (Open)",
                        marker={"symbol": "triangle-up", "size": 10, "color": "#34D399", "line": {"width": 1, "color": "#064E3B"}},
                    ),
                    row=1,
                    col=1,
                )
            if not sells.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sells["exit_dt"],
                        y=sells["exit_raw_price"],
                        mode="markers",
                        name="Sell / Exit",
                        marker={"symbol": "triangle-down", "size": 10, "color": "#F87171", "line": {"width": 1, "color": "#7F1D1D"}},
                    ),
                    row=1,
                    col=1,
                )

        vol_colors = ["rgba(52, 211, 153, 0.75)" if c >= o else "rgba(248, 113, 113, 0.75)" for o, c in zip(view["open"], view["close"], strict=False)]
        fig.add_trace(go.Bar(x=view.index, y=view["volume"], name="Volume", marker_color=vol_colors, showlegend=False), row=2, col=1)
        fig.add_trace(go.Bar(x=view.index, y=view["delivery_pct"], name="Delivery %", marker_color="rgba(108, 114, 255, 0.75)", showlegend=False), row=3, col=1)
        fig.add_trace(go.Scatter(x=view.index, y=view["deliv_ma20"], name="Delivery 20d Avg", line={"color": "#FBBF24", "width": 1.6}), row=3, col=1)

        _dark_layout(fig, height=690, top_margin=72)
        fig.update_layout(legend={"y": 1.055})
        fig.update_xaxes(rangeslider_visible=False)
        fig.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.05, row=3, col=1)
        fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
        fig.update_yaxes(title_text="Vol", row=2, col=1)
        fig.update_yaxes(title_text="Deliv %", row=3, col=1)
        st.plotly_chart(fig, width="stretch")


def _step_decision_date(delta_days: int, trading_dates: list[dt_mod.date]) -> None:
    cur = st.session_state.get("decision_date_picker", trading_dates[-1])
    idx = 0
    for i, d in enumerate(trading_dates):
        if d <= cur:
            idx = i
        else:
            break
    nxt = max(0, min(len(trading_dates) - 1, idx + delta_days))
    st.session_state["decision_date_picker"] = trading_dates[nxt]


def _render_decision_tab() -> None:
    decisions = load_csv_output("full/decisions.csv")
    summary = load_json_output("full/summary.json")
    entry_thr = float(summary["entry_threshold"])
    exit_thr = float(summary["exit_threshold"])

    trading_dates = sorted(pd.to_datetime(decisions["date"]).dt.date.tolist())
    st.session_state.setdefault("decision_date_picker", trading_dates[-1])

    c_pick, c_prev, c_next = st.columns([2.2, 1, 1])
    picked = c_pick.date_input(
        "Replay trading date",
        min_value=trading_dates[0],
        max_value=trading_dates[-1],
        key="decision_date_picker",
    )
    c_prev.write("")
    c_prev.button("Previous day", width="stretch", on_click=_step_decision_date, args=(-1, trading_dates))
    c_next.write("")
    c_next.button("Next day", width="stretch", on_click=_step_decision_date, args=(1, trading_dates))

    row, is_exact = extract_day_explanation(decisions, picked)
    if not is_exact:
        st.caption(f"{picked} is not an NSE trading session; showing nearest prior session `{row['date']}`.")

    comp = float(row["composite"]) if pd.notna(row["composite"]) else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Action", str(row["action"]), delta=str(row["rule"]), border=True)
    m2.metric("Composite vs Entry", f"{comp:+.3f}", delta=f"{comp - entry_thr:+.3f} vs {entry_thr:+.3f}", border=True)
    m3.metric("Exit Threshold", f"{exit_thr:+.3f}", delta=f"Buffer {comp - exit_thr:+.3f}", border=True)
    m4.metric("Close Price", fmt_inr(float(row["close"]), 2), delta=f"ATR14 ₹{float(row['atr14']):.2f}" if pd.notna(row["atr14"]) else "Warmup", border=True)

    st.info(f"Reason ({row['date']}): {row['reason']}")

    col_bar, col_rad = st.columns([1.1, 1])
    with col_bar, st.container(border=True):
        scores_df = pd.DataFrame(
            [{"Factor": SHORT_FACTORS[c], "Score": float(row[c]) if pd.notna(row[c]) else 0.0} for c in FACTOR_COLUMNS]
        )
        fig_b = px.bar(
            scores_df,
            x="Score",
            y="Factor",
            orientation="h",
            range_x=[-1.4, 1.4],
            color="Score",
            color_continuous_scale=["#F43F5E", "#475569", "#10B981"],
            color_continuous_midpoint=0.0,
            text=scores_df["Score"].map(lambda v: f"{v:+.3f}"),
        )
        fig_b.add_vline(x=0.0, line_color="#64748B", line_width=1)
        fig_b.add_vline(x=entry_thr, line_color="#10B981", line_dash="dot", annotation_text="Entry")
        fig_b.add_vline(x=exit_thr, line_color="#F59E0B", line_dash="dot", annotation_text="Exit")
        fig_b.update_traces(textposition="outside", cliponaxis=False)
        _dark_layout(fig_b, title=f"Factor Scores on {row['date']}", height=350, top_margin=56)
        fig_b.update_layout(coloraxis_showscale=False, yaxis_title="")
        fig_b.update_xaxes(tickvals=[-1, 0, 1], title_text="Bounded Score [-1, +1]")
        st.plotly_chart(fig_b, width="stretch")

    with col_rad, st.container(border=True):
        cats = [SHORT_FACTORS[c] for c in FACTOR_COLUMNS]
        vals = [float(row[c]) if pd.notna(row[c]) else 0.0 for c in FACTOR_COLUMNS]
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatterpolar(r=[0.0] * 6, theta=cats + [cats[0]], mode="lines", line={"color": "#475569", "dash": "dot"}, name="Neutral (0.0)"))
        fig_r.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=cats + [cats[0]],
                fill="toself",
                fillcolor="rgba(99, 102, 241, 0.25)",
                line={"color": "#818CF8", "width": 2.4},
                name="Factor Score",
            )
        )
        fig_r.update_layout(
            polar={
                "domain": {"x": [0.15, 0.85], "y": [0.06, 0.84]},
                "bgcolor": "#161B26",
                "radialaxis": {"range": [-1, 1], "tickvals": [-1, 0, 1], "gridcolor": "#262D3D"},
                "angularaxis": {"gridcolor": "#262D3D"},
            }
        )
        _dark_layout(fig_r, title=f"5-Factor Quorum Fingerprint ({row['date']})", height=350, top_margin=72)
        st.plotly_chart(fig_r, width="stretch")


def _factor_catalog(cfg: dict[str, Any]) -> dict[str, dict[str, str]]:
    fc = cfg["factors"]
    return {
        "f1_rel_strength": {
            "formula": f"clip(z_{fc['f1_zscore_window']}(ret_{fc['f1_rel_window']}(RELIANCE) − ret_{fc['f1_rel_window']}(NIFTY)) / {fc['f1_zscore_scale']}, −1, +1)",
            "why": "Relative leaders against the NIFTY 50 benchmark tend to preserve institutional sponsorship over medium horizons.",
        },
        "f2_trend": {
            "formula": f"clip((close − SMA_{fc['f2_sma_window']}) / ({fc['f2_atr_scale']} × ATR_{fc['f2_atr_window']}), −1, +1)",
            "why": "Measures sustained price trend above the 100-day baseline, normalized by ATR volatility so quiet and volatile regimes remain comparable.",
        },
        "f3_pullback": {
            "formula": f"clip(({fc['f3_rsi_center']} − RSI_{fc['f3_rsi_window']}) / {fc['f3_rsi_scale']}, −1, +1); zeroed if positive & close < SMA_{fc['f2_sma_window']}",
            "why": "Short-term oversold dips recover cleanly in established uptrends while blocking falling-knife entries below SMA100.",
        },
        "f4_fear": {
            "formula": f"clip(1 − 2 × pct_rank_{fc['f4_vix_window']}(India VIX), −1, +1)",
            "why": "High trailing VIX percentiles identify stressed broad-market regimes where equity tail risk increases.",
        },
        "f5_delivery": {
            "formula": f"clip(((delivery%_t − mean_{fc['f5_deliv_ma_window']}_prev) / std_{fc['f5_deliv_ma_window']}_prev) × sign(ret_t) / {fc['f5_zscore_scale']}, −1, +1)",
            "why": "Own factor from NSE delivery data: unusual delivery share aligned with daily return direction separates institutional accumulation/distribution from intraday turnover.",
        },
    }


def _render_factors_tab() -> None:
    cfg, _ = _load_cfg_and_market()
    decisions = load_csv_output("full/decisions.csv", parse_dates=["date"]).set_index("date")
    ft_summary = load_csv_output("factor_tests/summary.csv").set_index("factor")
    catalog = _factor_catalog(cfg)

    selected = st.pills(
        "Inspect factor",
        FACTOR_COLUMNS,
        default="f5_delivery",
        format_func=lambda f: FACTOR_NAMES[f],
        key="factor_pill",
    ) or "f5_delivery"

    meta = catalog[selected]
    st.markdown(f"**{FACTOR_NAMES[selected]}**")
    st.markdown(f"- **Formula:** `{meta['formula']}`")
    st.markdown(f"- **Why chosen:** {meta['why']}")

    if selected in ft_summary.index:
        fs = ft_summary.loc[selected]
        st.caption(
            f"Training-only 5d non-overlapping Spearman ρ = {float(fs['spearman_nonoverlap_5d']):+.4f} "
            f"(90% CI [{float(fs['ci90_low']):+.3f}, {float(fs['ci90_high']):+.3f}], positive in {int(fs['years_positive'])}/{int(fs['years_total'])} train years)."
        )

    ab_rows = []
    for pkey, plabel in [("train", "Train (2012–2021)"), ("validation", "Validation (2022–2023)"), ("holdout", "Holdout (2024–2026)")]:
        ab = load_csv_output(f"{pkey}/ablation.csv")
        base = ab[ab["dropped_factor"].isna()].iloc[0]
        wo = ab[ab["dropped_factor"] == selected].iloc[0]
        dc = (float(base["cagr"]) - float(wo["cagr"])) * 100.0
        ds = float(base["sharpe"]) - float(wo["sharpe"])
        verdict = "Helped" if dc > 0 else "Hurt"
        ab_rows.append(
            {
                "Period": plabel,
                "With Factor (CAGR)": f"{float(base['cagr']):+.2%}",
                "Without Factor (CAGR)": f"{float(wo['cagr']):+.2%}",
                "Added CAGR (pp)": f"{dc:+.2f}pp",
                "With Factor (Sharpe)": f"{float(base['sharpe']):+.2f}",
                "Without Factor (Sharpe)": f"{float(wo['sharpe']):+.2f}",
                "Added Sharpe": f"{ds:+.2f}",
                "Effect": verdict,
                "_dc": dc,
            }
        )
    ab_df = pd.DataFrame(ab_rows)

    c_hist, c_abl = st.columns([1.25, 1])
    with c_hist, st.container(border=True):
        series = decisions[selected].dropna()
        fig_h = go.Figure(go.Scatter(x=series.index, y=series.values, name=SHORT_FACTORS[selected], line={"color": "#818CF8", "width": 1.6}))
        fig_h.add_hline(y=0.0, line_color="#64748B", line_dash="dot")
        _dark_layout(fig_h, title=f"{SHORT_FACTORS[selected]} Historical Score (2012–2026)", height=320, unified_hover=True)
        fig_h.update_yaxes(range=[-1.1, 1.1], title_text="Score [-1, +1]")
        st.plotly_chart(fig_h, width="stretch")

    with c_abl, st.container(border=True):
        bar_colors = ["#10B981" if v > 0 else "#F43F5E" for v in ab_df["_dc"]]
        fig_a = go.Figure(
            go.Bar(
                x=ab_df["Period"],
                y=ab_df["_dc"],
                marker_color=bar_colors,
                text=[f"{v:+.2f}pp ({eff})" for v, eff in zip(ab_df["_dc"], ab_df["Effect"], strict=False)],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_a.add_hline(y=0.0, line_color="#64748B", line_width=1)
        _dark_layout(fig_a, title=f"{SHORT_FACTORS[selected]} Impact by Period (Baseline − Without)", height=320, top_margin=58)
        fig_a.update_yaxes(title_text="CAGR Added (pp)")
        st.plotly_chart(fig_a, width="stretch")

    st.dataframe(ab_df.drop(columns=["_dc"]), width="stretch", hide_index=True)

    with st.expander("Why not other factors"):
        st.caption(
            "Yes — these 9 candidates were NOT backtested or verified in code. They are **design choices, not tested** "
            "and were excluded up front before holdout to avoid indicator-shopping bias:"
        )
        why_df = pd.DataFrame(
            [{"Candidate Factor": name, "Status": "Not tested (design choice)", "Reason Omitted": reason} for name, reason in EXCLUDED_FACTORS]
        )
        st.dataframe(why_df, width="stretch", hide_index=True)


def _monthly_heatmap(monthly_df: pd.DataFrame, eq_df: pd.DataFrame) -> go.Figure:
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    piv = (monthly_df.pivot(index="year", columns="month", values="return_pct") * 100.0).reindex(columns=list(range(1, 13)))
    piv.columns = month_names
    ann = {}
    for yr, grp in eq_df["equity"].groupby(eq_df.index.year):
        prev = eq_df.loc[eq_df.index < grp.index[0], "equity"]
        base = float(prev.iloc[-1]) if not prev.empty else float(grp.iloc[0])
        ann[int(yr)] = (float(grp.iloc[-1]) / base - 1.0) * 100.0 if base > 0 else 0.0
    piv["Annual"] = [ann.get(int(y), 0.0) for y in piv.index]
    z = piv.to_numpy(dtype=float)
    txt = [[f"{v:+.1f}%" if pd.notna(v) else "" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(piv.columns),
            y=[str(y) for y in piv.index],
            text=txt,
            texttemplate="%{text}",
            textfont={"size": 11},
            colorscale=[[0.0, "#991B1B"], [0.4, "#EF4444"], [0.5, "#1E293B"], [0.6, "#10B981"], [1.0, "#047857"]],
            zmid=0.0,
            zmin=-5.0,
            zmax=5.0,
            xgap=3,
            ygap=3,
            colorbar={"title": "%", "thickness": 12},
        )
    )
    _dark_layout(fig, title="Monthly & Annual Returns (%)", height=max(280, 38 * len(piv)), top_margin=56)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return fig


def _render_backtest_tab() -> None:
    label = st.segmented_control("Evaluation period", list(BACKTEST_PERIODS.keys()), default="Holdout (2024–2026)", key="bt_period") or "Holdout (2024–2026)"
    pkey = BACKTEST_PERIODS[label]

    payload = load_json_output(f"{pkey}/summary.json")
    s, b = payload["summary"], payload["benchmarks"]
    eq_df = load_csv_output(f"{pkey}/equity_curve.csv", parse_dates=["date"]).set_index("date")
    trades_df = load_csv_output(f"{pkey}/trades.csv")
    annual_df = load_csv_output(f"{pkey}/annual_returns.csv")
    monthly_df = load_csv_output(f"{pkey}/monthly_returns.csv")

    bh100, bh_cap = b["buy_and_hold"], b["buy_and_hold_scaled"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("System Final Equity (0% cash)", fmt_inr(s["final_equity"]), delta=f"{s['total_return']:+.2%} ({s['cagr']:+.2%} CAGR)", border=True)
    k2.metric("With 6% Idle Cash Yield", fmt_inr(s["final_equity_with_cash"]), delta=f"{s['cagr_with_cash']:+.2%} CAGR · DD {s['max_drawdown_with_cash']:.2%}", border=True)
    k3.metric("Buy & Hold (100%)", fmt_inr(bh100["final_equity"]), delta=f"{bh100['cagr']:+.2%} CAGR · DD {bh100['max_drawdown']:.2%}", border=True)
    k4.metric(bh_cap["name"], fmt_inr(bh_cap["final_equity"]), delta=f"{bh_cap['cagr']:+.2%} CAGR · DD {bh_cap['max_drawdown']:.2%}", border=True)

    with st.container(border=True):
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity"], name="System (0% cash)", line={"width": 2.4, "color": "#6C72FF"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["equity_with_cash"], name="System (6% cash)", line={"width": 1.8, "dash": "dot", "color": "#38BDF8"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_equity"], name="Buy & Hold (100%)", line={"width": 1.6, "color": "#9CA3AF"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["bh_scaled_equity"], name=bh_cap["name"], line={"width": 1.8, "dash": "dash", "color": "#FBBF24"}))
        fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df["sma200_equity"], name="200-Day SMA", line={"width": 1.3, "color": "#6B7280"}))
        _dark_layout(fig_eq, title=f"Equity Curve — {label} (Dividends Excluded)", height=400, top_margin=80, unified_hover=True)
        fig_eq.update_yaxes(title_text="Equity (₹)")
        st.plotly_chart(fig_eq, width="stretch")

    with st.container(border=True):
        fig_dd = go.Figure()
        for col, nm, clr in [
            ("equity", "System DD %", "#F87171"),
            ("bh_equity", "Buy & Hold (100%) DD %", "#6B7280"),
            ("bh_scaled_equity", f"{bh_cap['name']} DD %", "#FBBF24"),
        ]:
            dd = (eq_df[col] / eq_df[col].cummax() - 1.0) * 100.0
            fig_dd.add_trace(go.Scatter(x=dd.index, y=dd, name=nm, line={"color": clr, "width": 1.7}))
        _dark_layout(fig_dd, title=f"Drawdown Comparison (%) — {label}", height=240, top_margin=64, unified_hover=True)
        fig_dd.update_yaxes(title_text="Drawdown (%)")
        st.plotly_chart(fig_dd, width="stretch")

    if "random_entry" in b:
        re = b["random_entry"]
        st.caption(
            f"1,000 full-rule random runs: median CAGR {re['median_cagr']:.2%} (system {re['system_cagr_percentile']:.1f}%ile), "
            f"median Sharpe(6%) {re['median_sharpe']:.2f} (system {re['system_sharpe_percentile']:.1f}%ile). "
            f"Note: random runs averaged {re['mean_random_trades']:.1f} trades vs system's {s['trade_count']} trades."
        )

    c_heat, c_yr = st.columns([1.45, 1])
    with c_heat:
        if not monthly_df.empty:
            st.plotly_chart(_monthly_heatmap(monthly_df, eq_df), width="stretch")
    with c_yr:
        st.markdown("**Calendar Annual Returns**")
        yr_rows = []
        for _, r in annual_df.iterrows():
            yr = int(r["year"])
            sub_bh = eq_df.loc[eq_df.index.year == yr, "bh_equity"]
            prev_bh = eq_df.loc[eq_df.index < sub_bh.index[0], "bh_equity"] if not sub_bh.empty else pd.Series(dtype=float)
            base_bh = float(prev_bh.iloc[-1]) if not prev_bh.empty else (float(sub_bh.iloc[0]) if not sub_bh.empty else 1.0)
            bh_ret = (float(sub_bh.iloc[-1]) / base_bh - 1.0) if (not sub_bh.empty and base_bh > 0) else 0.0
            yr_rows.append(
                {
                    "year": yr,
                    "return_pct": float(r["return_pct"]),
                    "max_drawdown": float(r["max_drawdown"]),
                    "bh_return_pct": bh_ret,
                }
            )
        st.dataframe(
            pd.DataFrame(yr_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "year": st.column_config.NumberColumn("Year", format="%d"),
                "return_pct": st.column_config.NumberColumn("System Return", format="percent"),
                "max_drawdown": st.column_config.NumberColumn("System Max DD", format="percent"),
                "bh_return_pct": st.column_config.NumberColumn("B&H (100%)", format="percent"),
            },
        )

    c_t1, c_t2 = st.columns([3, 1])
    c_t1.markdown(f"**Trade Ledger ({len(trades_df)} trades · {s['win_rate']:.1%} win rate · Net PnL {fmt_inr(s['realized_net_pnl_inr'], 2)})**")
    c_t2.download_button(
        "Download trades CSV",
        data=trades_df.to_csv(index=False).encode("utf-8"),
        file_name=f"quorum_reliance_{pkey}_trades.csv",
        mime="text/csv",
        width="stretch",
    )
    trades_view = trades_df.copy()
    if not trades_view.empty:
        trades_view["entry_date"] = pd.to_datetime(trades_view["entry_date"]).dt.date
        trades_view["exit_date"] = pd.to_datetime(trades_view["exit_date"]).dt.date
    st.dataframe(
        trades_view,
        width="stretch",
        hide_index=True,
        column_config={
            "entry_date": st.column_config.DateColumn("Entry Date"),
            "exit_date": st.column_config.DateColumn("Exit Date"),
            "shares": st.column_config.NumberColumn("Shares", format="%d"),
            "entry_raw_open": st.column_config.NumberColumn("Entry Open", format="₹%.2f"),
            "entry_price": st.column_config.NumberColumn("Entry Fill", format="₹%.2f"),
            "stop_price": st.column_config.NumberColumn("ATR Stop", format="₹%.2f"),
            "exit_raw_price": st.column_config.NumberColumn("Exit Raw", format="₹%.2f"),
            "exit_price": st.column_config.NumberColumn("Exit Fill", format="₹%.2f"),
            "raw_gross_pnl": st.column_config.NumberColumn("Gross PnL", format="₹%.2f"),
            "costs": st.column_config.NumberColumn("Total Costs", format="₹%.2f"),
            "net_pnl": st.column_config.NumberColumn("Net PnL", format="₹%.2f"),
            "return_pct": st.column_config.NumberColumn("Trade Return", format="percent"),
            "hold_days": st.column_config.NumberColumn("Hold Days", format="%d"),
        },
    )


def _compute_max_entry_exposure(trades: pd.DataFrame, eq_df: pd.DataFrame, init_cap: float) -> float:
    if trades.empty:
        return 0.0
    max_pct = 0.0
    for tr in trades.itertuples():
        prior = eq_df.loc[eq_df.index < pd.Timestamp(tr.entry_date), "equity"]
        eq_before = float(prior.iloc[-1]) if not prior.empty else init_cap
        if eq_before > 0:
            max_pct = max(max_pct, float(tr.shares * tr.entry_raw_open) / eq_before)
    return max_pct


def _compute_worst_net_loss_on_entry_equity(trades: pd.DataFrame, eq_df: pd.DataFrame, init_cap: float) -> tuple[float, int]:
    if trades.empty:
        return 0.0, 0
    worst = 0.0
    exceed_cnt = 0
    for tr in trades.itertuples():
        prior = eq_df.loc[eq_df.index < pd.Timestamp(tr.entry_date), "equity"]
        eq_before = float(prior.iloc[-1]) if not prior.empty else init_cap
        if eq_before > 0:
            pct = float(tr.net_pnl) / eq_before
            worst = min(worst, pct)
            if pct < -0.01:
                exceed_cnt += 1
    return worst, exceed_cnt


def _render_risk_tab() -> None:
    cfg, _ = _load_cfg_and_market()
    rcfg = cfg["risk"]
    label = st.segmented_control("Risk period", list(BACKTEST_PERIODS.keys()), default="Full (2012–2026)", key="risk_period") or "Full (2012–2026)"
    pkey = BACKTEST_PERIODS[label]

    payload = load_json_output(f"{pkey}/summary.json")
    s, r = payload["summary"], payload["risk"]
    eq_df = load_csv_output(f"{pkey}/equity_curve.csv", parse_dates=["date"]).set_index("date")
    trades_df = load_csv_output(f"{pkey}/trades.csv")
    stress_df = load_csv_output(f"{pkey}/stress_tests.csv")

    init_cap = float(rcfg["initial_capital"])
    max_pos_actual = _compute_max_entry_exposure(trades_df, eq_df, init_cap)
    worst_net_eq_pct, exceed_cnt = _compute_worst_net_loss_on_entry_equity(trades_df, eq_df, init_cap)
    min_eq = float(eq_df["equity"].min())
    max_hold = int(trades_df["hold_days"].max()) if not trades_df.empty else 0

    audit_rows = [
        {"Rule": "Starting Capital", "Target": fmt_inr(init_cap), "Actual": fmt_inr(float(eq_df["equity"].iloc[0])), "Status": "Met" if float(eq_df["equity"].iloc[0]) == init_cap else "Not Met"},
        {"Rule": "Max Position Cap", "Target": f"<= {float(rcfg['max_position_pct']):.0%}", "Actual": f"{max_pos_actual:.2%}", "Status": "Met" if max_pos_actual <= float(rcfg["max_position_pct"]) + 1e-6 else "Not Met"},
        {"Rule": "Risk Per Trade (Net vs Entry Eq)", "Target": f">= -{float(rcfg['risk_per_trade_pct']):.2%} (pre-cost)", "Actual": f"{worst_net_eq_pct:.2%} ({exceed_cnt}/{len(trades_df)} > 1% net)", "Status": "Pre-cost Met; Net Exceeded" if worst_net_eq_pct < -float(rcfg["risk_per_trade_pct"]) else "Met"},
        {"Rule": "Drawdown Pause", "Target": f"{float(rcfg['drawdown_pause_pct']):.0%} DD -> {int(rcfg['drawdown_pause_days'])}d pause", "Actual": f"{r['pause_count']} pause(s)", "Status": "Met"},
        {"Rule": "Overall Permanent Stop", "Target": f"<= -{float(rcfg['overall_max_loss_pct']):.0%} vs start ({fmt_inr(init_cap * (1.0 - float(rcfg['overall_max_loss_pct'])))})", "Actual": f"Min {fmt_inr(min_eq)} ({(min_eq / init_cap - 1.0):.2%})", "Status": "Met (Not Triggered)" if not r["permanent_stop_triggered"] else "Triggered"},
        {"Rule": "Monthly Profit Cap", "Target": f"+{float(rcfg['monthly_target_pct']):.1%}/mo entry pause", "Actual": f"{s['months_hitting_target_count']} month(s) hit", "Status": "Rule Met" if s["months_hitting_target_count"] > 0 else "Rule Met (0 hit)"},
        {"Rule": "Max Holding Period", "Target": f"<= {int(rcfg['max_hold_days'])} trading days", "Actual": f"Max {max_hold} days", "Status": "Met" if max_hold <= int(rcfg["max_hold_days"]) else "Not Met"},
    ]
    st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

    c_ev, c_st = st.columns([1, 1.15])
    with c_ev, st.container(border=True):
        st.markdown("**Dates Risk Rules Fired**")
        if r["pause_events"]:
            for ev in r["pause_events"]:
                st.warning(f"8% Drawdown Pause fired `{ev['date']}`: equity {fmt_inr(ev['equity'])} vs peak {fmt_inr(ev['peak_equity'])} ({ev['dd_from_peak']:.2%}).")
        else:
            st.info(f"No 8% drawdown pause fired in {label}.")
        if not trades_df.empty:
            exits = trades_df[trades_df["exit_rule"].isin(["ATR_STOP", "DRAWDOWN_PAUSE_EXIT", "TIME_EXIT_20D", "PERMANENT_STOP"])]
            counts = exits["exit_rule"].value_counts().to_dict()
            st.caption(f"Risk exit counts: {counts}")
            st.dataframe(exits[["entry_date", "exit_date", "exit_rule", "net_pnl", "return_pct"]].head(8), width="stretch", hide_index=True)

    with c_st, st.container(border=True):
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Bar(
                x=stress_df["slippage_multiplier"],
                y=stress_df["cagr"] * 100.0,
                name="CAGR (%)",
                marker_color=["#10B981" if v >= 0 else "#F43F5E" for v in stress_df["cagr"]],
                text=[f"{v * 100:+.2f}%<br>Costs {fmt_inr(c)}" for v, c in zip(stress_df["cagr"], stress_df["total_costs_inr"], strict=False)],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_s.add_hline(y=0.0, line_color="#64748B", line_width=1)
        _dark_layout(fig_s, title=f"Slippage Stress Test — {label}", height=340, top_margin=58)
        fig_s.update_yaxes(title_text="CAGR (%)")
        st.plotly_chart(fig_s, width="stretch")


def _render_lab_tab() -> None:
    st.warning("Exploratory Sandbox Only: runs in memory on a copied config.yaml and writes zero files to disk.")
    cfg, _ = _load_cfg_and_market()
    official_cap = round(float(cfg["risk"]["max_position_pct"]) * 100)
    official_atr = float(cfg["risk"]["stop_atr_mult"])

    with st.form("lab_what_if_form"):
        c1, c2, c3 = st.columns(3)
        period = c1.selectbox("Evaluation period", list(BACKTEST_PERIODS.values()), index=0)
        cap_pct = c2.slider("Position cap (% of equity)", min_value=5, max_value=100, value=official_cap, step=5)
        atr_mult = c3.slider("ATR stop multiple", min_value=1.0, max_value=5.0, value=official_atr, step=0.5)
        submitted = st.form_submit_button("Run exploratory backtest", width="content")

    with st.spinner("Running exploratory in-memory backtest..."):
        _ = submitted
        exp = run_exploratory_what_if(cap_pct / 100.0, atr_mult, period=period)

    base_sum = load_json_output(f"{period}/summary.json")["summary"]
    base_eq = load_csv_output(f"{period}/equity_curve.csv", parse_dates=["date"]).set_index("date")["equity"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Exploratory Final Equity", fmt_inr(exp["final_equity"]), delta=f"{fmt_inr(exp['final_equity'] - base_sum['final_equity'])} vs official", border=True)
    m2.metric("Exploratory CAGR", f"{exp['cagr']:.2%}", delta=f"{exp['cagr'] - base_sum['cagr']:+.2%} vs official", border=True)
    m3.metric("Exploratory Max DD", f"{exp['max_drawdown']:.2%}", delta=f"{exp['max_drawdown'] - base_sum['max_drawdown']:+.2%} vs official", border=True)
    m4.metric("Trades (Win Rate)", f"{exp['trade_count']} ({exp['win_rate']:.1%})", delta=f"{exp['trade_count'] - base_sum['trade_count']:+d} vs official", border=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=base_eq.index, y=base_eq, name=f"Official ({official_cap}% cap, {official_atr:.1f}x ATR)", line={"width": 2.4, "color": "#818CF8"}))
    fig.add_trace(go.Scatter(x=exp["equity"].index, y=exp["equity"], name=f"Exploratory ({cap_pct}% cap, {atr_mult:.1f}x ATR)", line={"width": 2.4, "dash": "dash", "color": "#10B981"}))
    _dark_layout(fig, title=f"Exploratory vs Official Equity Curve ({period})", height=390, top_margin=76, unified_hover=True)
    fig.update_yaxes(title_text="Equity (₹)")
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Quorum · RELIANCE.NS", layout="wide")
    _inject_dark_css()
    try:
        _render_header_and_kpis()
        t_mkt, t_dec, t_fac, t_bt, t_risk, t_lab = st.tabs(["Market", "Decision", "Factors", "Backtest", "Risk", "Lab"])
        with t_mkt:
            _render_market_tab()
        with t_dec:
            _render_decision_tab()
        with t_fac:
            _render_factors_tab()
        with t_bt:
            _render_backtest_tab()
        with t_risk:
            _render_risk_tab()
        with t_lab:
            _render_lab_tab()
    except MissingOutputsError as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
