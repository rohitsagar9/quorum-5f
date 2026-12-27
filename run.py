"""End-to-end runner enforcing strict train -> validation -> frozen holdout discipline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.backtest import BacktestResult, run_backtest
from src.data import load_cached_dataset, load_config
from src.engine import calibrate_thresholds, compute_composite
from src.evaluate import (
    block_bootstrap_ci,
    run_ablation,
    run_buy_and_hold,
    run_cost_stress_tests,
    run_factor_tests,
    run_random_entry_benchmark,
    run_scaled_buy_and_hold,
    run_sma200_benchmark,
)
from src.factors import compute_all_factors
from src.metrics import (
    compute_equity_with_cash_yield,
    compute_periodic_returns,
    summarize_performance,
)


def _save_period_outputs(
    name: str,
    res: BacktestResult,
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    start_date: str,
    end_date: str | None,
    out_dir: Path,
    run_bootstrap: bool = False,
    run_random: bool = True,
) -> dict[str, Any]:
    pdir = out_dir / name
    pdir.mkdir(parents=True, exist_ok=True)

    summary = summarize_performance(res.equity_curve, res.trades, res.risk_summary, cfg)
    eq_df = res.equity_curve.copy()
    eq_df["equity_with_cash"] = compute_equity_with_cash_yield(
        res.equity_curve, float(cfg["evaluation"]["cash_return_rate"])
    )

    bh = run_buy_and_hold(market_df, cfg, start_date, end_date)
    sma200 = run_sma200_benchmark(market_df, cfg, start_date, end_date)
    rf = float(cfg["evaluation"]["risk_free_rate"])
    bh_scaled = run_scaled_buy_and_hold(
        bh["equity"],
        target_exposure=summary["avg_capital_invested_pct"],
        risk_free_rate=rf,
        label=f"Buy & Hold ({summary['avg_capital_invested_pct']:.1%} avg capital)",
    )

    eq_df["bh_equity"] = bh["equity"].reindex(eq_df.index)
    eq_df["bh_scaled_equity"] = bh_scaled["equity"].reindex(eq_df.index)
    eq_df["sma200_equity"] = sma200["equity"].reindex(eq_df.index)
    eq_df.to_csv(pdir / "equity_curve.csv")

    res.trades.to_csv(pdir / "trades.csv", index=False)
    res.decisions.to_csv(pdir / "decisions.csv", index=False)

    annual_df, monthly_df = compute_periodic_returns(res.equity_curve)
    annual_df.to_csv(pdir / "annual_returns.csv", index=False)
    monthly_df.to_csv(pdir / "monthly_returns.csv", index=False)

    run_ablation(
        market_df, factors_df, cfg, res.entry_threshold, res.exit_threshold, start_date, end_date
    ).to_csv(pdir / "ablation.csv", index=False)
    run_cost_stress_tests(
        market_df, factors_df, cfg, res.entry_threshold, res.exit_threshold, start_date, end_date
    ).to_csv(pdir / "stress_tests.csv", index=False)

    benchmarks = {
        "buy_and_hold": {k: v for k, v in bh.items() if k != "equity"},
        "buy_and_hold_scaled": {k: v for k, v in bh_scaled.items() if k != "equity"},
        "sma200": {k: v for k, v in sma200.items() if k != "equity"},
    }
    if run_random:
        benchmarks["random_entry"] = run_random_entry_benchmark(
            market_df, res, cfg, start_date, end_date
        )

    bootstrap = (
        block_bootstrap_ci(res.equity_curve["daily_return"].iloc[1:], cfg)
        if run_bootstrap
        else {}
    )
    payload = {
        "summary": summary,
        "risk": res.risk_summary,
        "benchmarks": benchmarks,
        "bootstrap": bootstrap,
        "entry_threshold": res.entry_threshold,
        "exit_threshold": res.exit_threshold,
    }
    with open(pdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def run_pipeline(config_path: str | Path = "config.yaml", phase: str = "full") -> None:
    cfg = load_config(config_path)
    pcfg = cfg["periods"]
    ecfg = cfg["engine"]
    out_dir = Path(cfg["evaluation"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    market_df = load_cached_dataset(config_path)
    factors_df = compute_all_factors(market_df, cfg)
    composite_all = compute_composite(factors_df)

    # Save training-only factor diagnostics (2012-2021)
    ftests = run_factor_tests(market_df, factors_df, pcfg["train_start"], pcfg["train_end"])
    ft_dir = out_dir / "factor_tests"
    ft_dir.mkdir(parents=True, exist_ok=True)
    ftests["summary"].to_csv(ft_dir / "summary.csv", index=False)
    ftests["yearly"].to_csv(ft_dir / "yearly.csv", index=False)
    ftests["buckets"].to_csv(ft_dir / "buckets.csv", index=False)
    ftests["correlation"].to_csv(ft_dir / "correlation.csv")

    if ecfg.get("entry_threshold") is not None and ecfg.get("exit_threshold") is not None:
        entry_thr = float(ecfg["entry_threshold"])
        exit_thr = float(ecfg["exit_threshold"])
    elif phase == "train_val":
        train_mask = (composite_all.index >= pd.Timestamp(pcfg["train_start"])) & (
            composite_all.index <= pd.Timestamp(pcfg["train_end"])
        )
        entry_thr, exit_thr = calibrate_thresholds(
            composite_all.loc[train_mask],
            float(ecfg["entry_percentile"]),
            float(ecfg["exit_percentile"]),
        )
        print(f"Calibrated 2012-2021 thresholds: entry={entry_thr:.12f}, exit={exit_thr:.12f}")
    else:
        raise RuntimeError(
            "Refusing to run holdout before entry_threshold and exit_threshold are frozen in config.yaml."
        )

    for name, title, s_dt, e_dt, do_boot in [
        ("train", "TRAIN SUMMARY (2012-2021)", pcfg["train_start"], pcfg["train_end"], False),
        ("validation", "VALIDATION SUMMARY (2022-2023)", pcfg["val_start"], pcfg["val_end"], True),
    ]:
        res = run_backtest(market_df, factors_df, cfg, entry_thr, exit_thr, s_dt, e_dt)
        payload = _save_period_outputs(
            name, res, market_df, factors_df, cfg, s_dt, e_dt, out_dir, run_bootstrap=do_boot, run_random=True
        )
        print(f"\n=== {title} ===")
        print(json.dumps(payload["summary"], indent=2))

    if phase == "train_val":
        print("\n[--phase train_val] 2024+ Holdout NOT executed.")
        return

    res_hold = run_backtest(
        market_df, factors_df, cfg, entry_thr, exit_thr, pcfg["holdout_start"], None
    )
    payload_hold = _save_period_outputs(
        "holdout",
        res_hold,
        market_df,
        factors_df,
        cfg,
        pcfg["holdout_start"],
        None,
        out_dir,
        run_bootstrap=True,
        run_random=True,
    )
    print("\n=== HOLDOUT SUMMARY (2024-2026, FROZEN ONCE) ===")
    print(json.dumps(payload_hold["summary"], indent=2))

    res_full = run_backtest(
        market_df, factors_df, cfg, entry_thr, exit_thr, pcfg["train_start"], None
    )
    _save_period_outputs(
        "full",
        res_full,
        market_df,
        factors_df,
        cfg,
        pcfg["train_start"],
        None,
        out_dir,
        run_bootstrap=False,
        run_random=False,
    )

    latest = res_full.decisions.iloc[-1].to_dict()
    latest["entry_threshold"] = entry_thr
    latest["exit_threshold"] = exit_thr
    with open(out_dir / "latest_decision.json", "w", encoding="utf-8") as f:
        json.dump(latest, f, indent=2)
    print(f"\nLatest ({latest['date']}): {latest['action']} | {latest['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Factor Trading Decision System (RELIANCE.NS)")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--phase", choices=["train_val", "full"], default="full")
    args = parser.parse_args()
    run_pipeline(config_path=args.config, phase=args.phase)


if __name__ == "__main__":
    main()
