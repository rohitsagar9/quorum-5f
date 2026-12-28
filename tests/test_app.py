"""Tests verifying Quorum outputs, one-page layout, and all interactive controls."""

import datetime as dt_mod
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


def test_quorum_layout_has_no_sidebar_radio_and_six_tabs():
    at = AppTest.from_file(APP_PATH, default_timeout=40).run()
    assert not at.exception
    assert len(at.sidebar) == 0
    assert len(at.radio) == 0
    assert [t.label for t in at.tabs] == ["Market", "Decision", "Factors", "Backtest", "Risk", "Lab"]
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Quorum · Five factors, one explained decision · RELIANCE.NS" in markdown_text


def test_market_segmented_control_switches_horizons():
    at = AppTest.from_file(APP_PATH, default_timeout=40).run()
    market_ctrl = next(w for w in at.get("segmented_control") if w.key == "market_horizon")
    for horizon in ("6M", "2Y", "Holdout", "Full"):
        market_ctrl.set_value(horizon).run()
        assert not at.exception, (horizon, at.exception)


def test_decision_date_picker_and_prev_next_buttons():
    at = AppTest.from_file(APP_PATH, default_timeout=40).run()
    picker = at.date_input[0]
    picker.set_value(dt_mod.date(2026, 12, 24)).run()
    assert not at.exception
    assert any("2026-12-24" in x.value for x in at.info)

    prev_btn = next(b for b in at.button if b.label == "Previous day")
    prev_btn.click().run()
    assert not at.exception
    assert at.date_input[0].value == dt_mod.date(2026, 12, 23)
    assert any("2026-12-23" in x.value for x in at.info)

    next_btn = next(b for b in at.button if b.label == "Next day")
    next_btn.click().run()
    assert not at.exception
    assert at.date_input[0].value == dt_mod.date(2026, 12, 24)


def test_factors_pills_and_excluded_expander():
    at = AppTest.from_file(APP_PATH, default_timeout=40).run()
    factor_pill = next(w for w in at.get("pills") if w.key == "factor_pill")
    for col in ("f1_rel_strength", "f2_trend", "f3_pullback", "f4_fear", "f5_delivery"):
        factor_pill.set_value(col).run()
        assert not at.exception, (col, at.exception)

    exp = next(e for e in at.expander if e.label == "Why not other factors")
    exp_text = "\n".join(c.value for c in exp.caption).lower()
    assert "design choices, not tested" in exp_text


def test_backtest_and_risk_controls():
    at = AppTest.from_file(APP_PATH, default_timeout=40).run()
    bt_ctrl = next(w for w in at.get("segmented_control") if w.key == "bt_period")
    for p in ("Validation (2022–2023)", "Train (2012–2021)", "Full (2012–2026)"):
        bt_ctrl.set_value(p).run()
        assert not at.exception, (p, at.exception)

    risk_ctrl = next(w for w in at.get("segmented_control") if w.key == "risk_period")
    risk_ctrl.set_value("Holdout (2024–2026)").run()
    assert not at.exception
    assert len(at.get("download_button")) >= 1


def test_lab_form_submission_runs_without_writing_files():
    before = {p: p.stat().st_mtime_ns for p in app.OUTPUTS_DIR.rglob("*") if p.is_file()}
    at = AppTest.from_file(APP_PATH, default_timeout=40).run()
    cap_slider = next(s for s in at.slider if "Position cap" in s.label)
    atr_slider = next(s for s in at.slider if "ATR stop" in s.label)
    period_box = next(s for s in at.selectbox if "Evaluation period" in s.label)
    cap_slider.set_value(15)
    atr_slider.set_value(3.0)
    period_box.set_value("validation")
    submit_btn = next(b for b in at.button if b.label == "Run exploratory backtest")
    submit_btn.click().run()
    assert not at.exception
    after = {p: p.stat().st_mtime_ns for p in app.OUTPUTS_DIR.rglob("*") if p.is_file()}
    assert before == after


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
