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
    for page in ("Today", "Performance", "Trades", "Factors (F5 Story)", "Risk & Stress"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, at.exception)
