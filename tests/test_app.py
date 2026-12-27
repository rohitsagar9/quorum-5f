"""Smoke tests verifying RELIANCE.NS outputs and dashboard rendering."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_outputs_exist_and_match_summary():
    for period in ("train", "validation", "holdout", "full"):
        summary = app.load_json_output(f"{period}/summary.json")
        trades = app.load_csv_output(f"{period}/trades.csv")
        eq = app.load_csv_output(f"{period}/equity_curve.csv")
        assert summary["summary"]["trade_count"] == len(trades)
        assert summary["summary"]["final_equity"] == pytest.approx(float(eq["equity"].iloc[-1]), rel=1e-9)

    latest = app.load_json_output("latest_decision.json")
    assert latest["action"] in {"BUY", "SELL", "HOLD", "STAY OUT"}
    assert "reason" in latest and len(latest["reason"]) > 0


def test_missing_output_raises_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUTPUTS_DIR", tmp_path)
    with pytest.raises(app.MissingOutputsError, match="python run.py"):
        app.load_json_output("latest_decision.json")


def test_dashboard_all_pages_render():
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    for page in ("Today", "Explain a day", "Performance", "Trades", "Costs", "Factors (F5 Story)", "Risk & Stress", "What-if"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, at.exception)


def test_explain_a_day_returns_saved_decision_fields():
    decisions = app.load_csv_output("full/decisions.csv")
    row, exact = app.extract_day_explanation(decisions, "2026-12-24")
    assert exact
    assert row["action"] in {"BUY", "SELL", "HOLD", "STAY OUT"}
    assert "rule" in row and "reason" in row and "composite" in row
    for col in ("f1_rel_strength", "f2_trend", "f3_pullback", "f4_fear", "f5_delivery"):
        assert col in row


def test_what_if_exploratory_runs_without_writing_files():
    before = {p: p.stat().st_mtime_ns for p in app.OUTPUTS_DIR.rglob("*") if p.is_file()}
    res = app.run_exploratory_what_if(position_cap_pct=0.20, stop_atr_mult=3.0, period="holdout")
    after = {p: p.stat().st_mtime_ns for p in app.OUTPUTS_DIR.rglob("*") if p.is_file()}
    assert res["final_equity"] > 0
    assert before == after


def test_costs_breakdown_computed_from_trades_matches_summary():
    trades = app.load_csv_output("holdout/trades.csv")
    summary = app.load_json_output("holdout/summary.json")["summary"]
    stats = app.compute_cost_breakdown_from_trades(trades)
    assert stats["gross_pnl"] == pytest.approx(summary["raw_gross_pnl_inr"], rel=1e-9)
    assert stats["total_costs"] == pytest.approx(summary["total_costs_inr"], rel=1e-9)
    assert stats["net_pnl"] == pytest.approx(summary["realized_net_pnl_inr"], rel=1e-9)
