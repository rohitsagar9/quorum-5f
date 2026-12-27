"""Training factor tests, benchmarks (Buy & Hold, capital-scaled, SMA200, random entry), ablation, and stress tests."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.backtest import (
    BacktestResult,
    PortfolioState,
    run_backtest,
    step_portfolio_day,
)
from src.engine import compute_composite
from src.factors import FACTOR_COLUMNS
from src.metrics import compute_cagr, compute_max_drawdown, compute_sharpe
from src.risk import RiskManager, compute_buy_costs


def _spearman(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 10 or df["x"].std() == 0 or df["y"].std() == 0:
        return 0.0, 1.0, len(df)
    res = stats.spearmanr(df["x"], df["y"])
    return float(res.statistic), float(res.pvalue), len(df)


def _nonoverlap_rho_ci(x: pd.Series, y: pd.Series, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 20:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    vals = []
    n = len(df)
    xv, yv = df["x"].to_numpy(), df["y"].to_numpy()
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if xv[idx].std() > 0 and yv[idx].std() > 0:
            vals.append(float(stats.spearmanr(xv[idx], yv[idx]).statistic))
    if not vals:
        return 0.0, 0.0
    return float(np.percentile(vals, 5)), float(np.percentile(vals, 95))


def run_factor_tests(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Training-only factor diagnostics against 5-day forward return from t+1 open."""
    fwd_5d = market_df["close"].shift(-5) / market_df["open"].shift(-1) - 1.0
    composite = compute_composite(factors_df)

    mask = (market_df.index >= pd.Timestamp(start_date)) & (market_df.index <= pd.Timestamp(end_date))
    fdf = factors_df.loc[mask, FACTOR_COLUMNS].copy()
    fdf["composite"] = composite.loc[mask]
    fwd = fwd_5d.loc[mask]

    summary_rows = []
    yearly_rows = []
    bucket_rows = []
    non_ov_idx = fdf.index[::5]

    for col in FACTOR_COLUMNS + ["composite"]:
        rho_d, p_d, n_d = _spearman(fdf[col], fwd)
        rho_nov, p_nov, n_nov = _spearman(fdf.loc[non_ov_idx, col], fwd.loc[non_ov_idx])
        ci_lo, ci_hi = _nonoverlap_rho_ci(fdf.loc[non_ov_idx, col], fwd.loc[non_ov_idx])

        pos_years = 0
        total_years = 0
        for yr, grp in fdf.loc[non_ov_idx].groupby(fdf.loc[non_ov_idx].index.year):
            r_y, p_y, n_y = _spearman(grp[col], fwd.loc[grp.index])
            if n_y >= 10:
                total_years += 1
                if r_y > 0:
                    pos_years += 1
            yearly_rows.append({"factor": col, "year": int(yr), "n": n_y, "spearman_rho": r_y, "p_value": p_y})

        summary_rows.append(
            {
                "factor": col,
                "n_obs": n_d,
                "spearman_daily": rho_d,
                "p_daily": p_d,
                "n_nonoverlap_5d": n_nov,
                "spearman_nonoverlap_5d": rho_nov,
                "p_nonoverlap_5d": p_nov,
                "ci90_low": ci_lo,
                "ci90_high": ci_hi,
                "years_positive": pos_years,
                "years_total": total_years,
                "weak_on_train": (rho_nov <= 0) or (ci_lo <= 0 <= ci_hi),
            }
        )

        valid_b = pd.DataFrame({"score": fdf[col], "fwd_5d": fwd}).dropna()
        if len(valid_b) >= 50:
            valid_b["bucket"] = pd.qcut(valid_b["score"], q=5, labels=["Q1 (Low)", "Q2", "Q3", "Q4", "Q5 (High)"], duplicates="drop")
            for bkt, bgrp in valid_b.groupby("bucket", observed=True):
                bucket_rows.append(
                    {
                        "factor": col,
                        "bucket": str(bkt),
                        "count": len(bgrp),
                        "mean_5d_return": float(bgrp["fwd_5d"].mean()),
                        "win_rate_5d": float((bgrp["fwd_5d"] > 0).mean()),
                    }
                )

    corr_matrix = fdf[FACTOR_COLUMNS].corr()
    return {
        "summary": pd.DataFrame(summary_rows),
        "yearly": pd.DataFrame(yearly_rows),
        "buckets": pd.DataFrame(bucket_rows),
        "correlation": corr_matrix,
    }


def run_buy_and_hold(
    market_df: pd.DataFrame, cfg: dict[str, Any], start_date: str | None, end_date: str | None
) -> dict[str, Any]:
    """Price-only Buy & Hold at first available open (dividends excluded)."""
    idx = market_df.index
    if start_date:
        idx = idx[idx >= pd.Timestamp(start_date)]
    if end_date:
        idx = idx[idx <= pd.Timestamp(end_date)]
    mdf = market_df.loc[idx]

    init_cap = float(cfg["risk"]["initial_capital"])
    ccfg = cfg["costs"]
    first_open = float(mdf["open"].iloc[0])
    fill_p = first_open * (1.0 + float(ccfg["slippage_pct"]))
    exch_sebi = float(ccfg["exchange_charge_pct"]) + float(ccfg["sebi_fee_pct"])
    fee_rate = float(ccfg["stt_buy_pct"]) + float(ccfg["stamp_duty_buy_pct"]) + exch_sebi * (1.0 + float(ccfg["gst_pct"]))
    shares = int(init_cap // (fill_p * (1.0 + fee_rate)))
    buy_cost = compute_buy_costs(shares, first_open, ccfg)
    cash = init_cap - shares * fill_p - buy_cost.explicit_total
    eq = pd.Series(cash + shares * mdf["close"].to_numpy(), index=mdf.index, name="bh_equity")
    rets = eq.pct_change().dropna()
    rf = float(cfg["evaluation"]["risk_free_rate"])
    return {
        "name": "Buy & Hold (100%)",
        "equity": eq,
        "final_equity": float(eq.iloc[-1]),
        "cagr": compute_cagr(eq),
        "max_drawdown": compute_max_drawdown(eq),
        "sharpe": compute_sharpe(rets, risk_free_rate=rf),
        "sharpe_rf0": compute_sharpe(rets, risk_free_rate=0.0),
        "exposure": 1.0,
    }


def run_scaled_buy_and_hold(
    bh_equity: pd.Series, target_exposure: float, risk_free_rate: float = 0.06, label: str | None = None
) -> dict[str, Any]:
    """Scale daily Buy & Hold returns by target capital exposure (dividends excluded)."""
    bh_rets = bh_equity.pct_change().fillna(0.0)
    scaled_rets = target_exposure * bh_rets
    init_cap = float(bh_equity.iloc[0])
    eq = init_cap * (1.0 + scaled_rets).cumprod()
    return {
        "name": label or f"Buy & Hold ({target_exposure:.1%} avg capital)",
        "equity": eq,
        "final_equity": float(eq.iloc[-1]),
        "cagr": compute_cagr(eq),
        "max_drawdown": compute_max_drawdown(eq),
        "sharpe": compute_sharpe(scaled_rets.iloc[1:], risk_free_rate=risk_free_rate),
        "sharpe_rf0": compute_sharpe(scaled_rets.iloc[1:], risk_free_rate=0.0),
        "exposure": float(target_exposure),
    }


def run_sma200_benchmark(
    market_df: pd.DataFrame, cfg: dict[str, Any], start_date: str | None, end_date: str | None
) -> dict[str, Any]:
    """Causal 200-day SMA rule (long at t+1 open if close > SMA200, sell at t+1 open if below)."""
    sma200 = market_df["close"].rolling(window=200, min_periods=200).mean()
    sig = (market_df["close"] > sma200).fillna(False).shift(1).fillna(False)

    idx = market_df.index
    if start_date:
        idx = idx[idx >= pd.Timestamp(start_date)]
    if end_date:
        idx = idx[idx <= pd.Timestamp(end_date)]
    mdf = market_df.loc[idx]
    s_sig = sig.loc[idx]

    ccfg = cfg["costs"]
    slip = float(ccfg["slippage_pct"])
    exch_sebi = float(ccfg["exchange_charge_pct"]) + float(ccfg["sebi_fee_pct"])
    buy_fee_rate = float(ccfg["stt_buy_pct"]) + float(ccfg["stamp_duty_buy_pct"]) + exch_sebi * (1.0 + float(ccfg["gst_pct"]))
    sell_fee_rate = float(ccfg["stt_sell_pct"]) + exch_sebi * (1.0 + float(ccfg["gst_pct"]))
    dp_fee = float(ccfg["dp_charge_sell_inr"])

    cash = float(cfg["risk"]["initial_capital"])
    shares = 0
    vals = []
    in_mkt = []
    for dt, row in mdf.iterrows():
        want_in = bool(s_sig.loc[dt])
        o, c = float(row["open"]), float(row["close"])
        if want_in and shares == 0:
            fp = o * (1.0 + slip)
            qty = int(cash // (fp * (1.0 + buy_fee_rate)))
            if qty > 0:
                cash -= qty * fp * (1.0 + buy_fee_rate)
                shares = qty
        elif not want_in and shares > 0:
            fp = o * (1.0 - slip)
            cash += shares * fp * (1.0 - sell_fee_rate) - dp_fee
            shares = 0
        vals.append(cash + shares * c)
        in_mkt.append(shares > 0)

    eq = pd.Series(vals, index=mdf.index, name="sma200_equity")
    rets = eq.pct_change().dropna()
    rf = float(cfg["evaluation"]["risk_free_rate"])
    return {
        "name": "200-Day SMA Rule",
        "equity": eq,
        "final_equity": float(eq.iloc[-1]),
        "cagr": compute_cagr(eq),
        "max_drawdown": compute_max_drawdown(eq),
        "sharpe": compute_sharpe(rets, risk_free_rate=rf),
        "sharpe_rf0": compute_sharpe(rets, risk_free_rate=0.0),
        "exposure": float(np.mean(in_mkt)),
    }


def run_random_entry_benchmark(
    market_df: pd.DataFrame,
    sys_res: BacktestResult,
    cfg: dict[str, Any],
    start_date: str | None,
    end_date: str | None,
) -> dict[str, Any]:
    """1,000 full-rule random-entry simulations sharing `step_portfolio_day` with matched exposure/holds."""
    from src.factors import compute_atr

    ecfg = cfg["evaluation"]
    rcfg = cfg["risk"]
    ccfg = cfg["costs"]
    n_runs = int(ecfg["random_benchmark_runs"])
    rf = float(ecfg["risk_free_rate"])
    rng = np.random.default_rng(int(ecfg["seed"]))

    atr_full = compute_atr(market_df, window=int(rcfg["atr_window"]))
    idx = sys_res.equity_curve.index
    mdf = market_df.loc[idx]
    adf = atr_full.loc[idx]

    # Pre-extract native Python lists so 1,000 trials finish quickly while executing identical step_portfolio_day math
    dates = list(mdf.index)
    date_strs = [d.strftime("%Y-%m-%d") for d in dates]
    opens = mdf["open"].astype(float).tolist()
    lows = mdf["low"].astype(float).tolist()
    closes = mdf["close"].astype(float).tolist()
    atrs = adf.astype(float).tolist()
    highs = closes  # high unused in step_portfolio_day

    sig_exits = (
        sys_res.trades.loc[sys_res.trades["exit_rule"] == "COMPOSITE_EXIT", "hold_days"].to_numpy(dtype=int)
        if not sys_res.trades.empty
        else np.array([], dtype=int)
    )
    if len(sig_exits) == 0:
        sig_exits = np.array([7], dtype=int)

    target_exp = float(sys_res.equity_curve["in_market"].mean())
    init_cap = float(rcfg["initial_capital"])
    n_days = len(dates)

    def _simulate_once(p_enter: float) -> tuple[float, float, float, float, float, int, bool]:
        risk_mgr = RiskManager.from_config(rcfg)
        state = PortfolioState(cash=init_cap, prev_close_equity=init_cap)
        target_hold = 0
        eq_arr = np.empty(n_days, dtype=float)
        ret_arr = np.empty(n_days, dtype=float)
        in_mkt_days = 0

        for i in range(n_days):
            dt = dates[i]
            eq_val, d_ret, entry_block_reason, opened_today = step_portfolio_day(
                state=state,
                risk_mgr=risk_mgr,
                dt=dt,
                day_open=opens[i],
                day_high=highs[i],
                day_low=lows[i],
                day_close=closes[i],
                risk_cfg=rcfg,
                costs_cfg=ccfg,
                date_str=date_strs[i],
            )
            if opened_today:
                target_hold = int(rng.choice(sig_exits))
            if state.shares > 0:
                in_mkt_days += 1

            if state.pending_order is None:
                atr_val = atrs[i]
                if state.shares == 0 and not entry_block_reason and not np.isnan(atr_val) and atr_val > 0:
                    if rng.random() < p_enter:
                        state.pending_order = "BUY"
                        state.pending_rule = "RANDOM_ENTRY"
                        state.pending_reason = "Random entry benchmark"
                        state.pending_atr = float(atr_val)
                elif state.shares > 0 and state.hold_days >= target_hold:
                    state.pending_order = "SELL"
                    state.pending_rule = "RANDOM_EXIT"
                    state.pending_reason = "Matched holding exit"

            eq_arr[i] = eq_val
            ret_arr[i] = d_ret

        eq_s = pd.Series(eq_arr, index=dates)
        ret_s = pd.Series(ret_arr[1:], index=dates[1:])
        return (
            compute_cagr(eq_s),
            compute_sharpe(ret_s, risk_free_rate=rf),
            compute_sharpe(ret_s, risk_free_rate=0.0),
            compute_max_drawdown(eq_s),
            in_mkt_days / n_days,
            len(state.trades),
            risk_mgr.permanent_stop,
        )

    mean_hold = float(np.mean(sig_exits))
    p_enter = float(np.clip(target_exp / max(1.0 - target_exp, 0.05) / max(mean_hold, 1.0), 0.005, 0.40))
    for _ in range(3):
        cal_exps = [_simulate_once(p_enter)[4] for _ in range(25)]
        obs = float(np.mean(cal_exps))
        if abs(obs - target_exp) < 0.015 or obs <= 1e-6:
            break
        p_enter = float(np.clip(p_enter * (target_exp / obs), 0.005, 0.60))

    cagrs, sharpes, sharpes0, maxdds, exps, trades_n, perm_stops = [], [], [], [], [], [], []
    for _ in range(n_runs):
        c, sh, sh0, md, ex, tn, ps = _simulate_once(p_enter)
        cagrs.append(c)
        sharpes.append(sh)
        sharpes0.append(sh0)
        maxdds.append(md)
        exps.append(ex)
        trades_n.append(tn)
        perm_stops.append(ps)

    sys_rets = sys_res.equity_curve["daily_return"].iloc[1:]
    sys_cagr = compute_cagr(sys_res.equity_curve["equity"])
    sys_sh = compute_sharpe(sys_rets, risk_free_rate=rf)
    sys_sh0 = compute_sharpe(sys_rets, risk_free_rate=0.0)
    sys_dd = compute_max_drawdown(sys_res.equity_curve["equity"])

    return {
        "n_runs": n_runs,
        "calibrated_p_enter": p_enter,
        "target_exposure": target_exp,
        "mean_random_exposure": float(np.mean(exps)),
        "mean_random_trades": float(np.mean(trades_n)),
        "permanent_stop_rate": float(np.mean(perm_stops)),
        "p05_cagr": float(np.percentile(cagrs, 5)),
        "median_cagr": float(np.median(cagrs)),
        "p95_cagr": float(np.percentile(cagrs, 95)),
        "p05_max_drawdown": float(np.percentile(maxdds, 5)),
        "median_max_drawdown": float(np.median(maxdds)),
        "p95_max_drawdown": float(np.percentile(maxdds, 95)),
        "p05_sharpe_rf0": float(np.percentile(sharpes0, 5)),
        "median_sharpe_rf0": float(np.median(sharpes0)),
        "p95_sharpe_rf0": float(np.percentile(sharpes0, 95)),
        "p05_sharpe": float(np.percentile(sharpes, 5)),
        "median_sharpe": float(np.median(sharpes)),
        "p95_sharpe": float(np.percentile(sharpes, 95)),
        "system_cagr_percentile": float(np.mean(np.array(cagrs) <= sys_cagr) * 100.0),
        "system_sharpe_percentile": float(np.mean(np.array(sharpes) <= sys_sh) * 100.0),
        "system_sharpe_rf0_percentile": float(np.mean(np.array(sharpes0) <= sys_sh0) * 100.0),
        "system_max_drawdown_percentile": float(np.mean(np.array(maxdds) <= sys_dd) * 100.0),
    }


def run_ablation(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    entry_threshold: float,
    exit_threshold: float,
    start_date: str,
    end_date: str | None,
) -> pd.DataFrame:
    """Leave-one-factor-out ablation holding entry/exit thresholds fixed.

    delta_sharpe = sharpe(without factor) - sharpe(baseline):
    negative means removing the factor hurt (factor helped); positive means removing it helped (factor hurt).
    """
    rf = float(cfg["evaluation"]["risk_free_rate"])
    base_res = run_backtest(
        market_df, factors_df, cfg, entry_threshold, exit_threshold, start_date, end_date
    )
    base_sh = compute_sharpe(base_res.equity_curve["daily_return"].iloc[1:], risk_free_rate=rf)
    base_cagr = compute_cagr(base_res.equity_curve["equity"])
    rows = [
        {
            "variant": "All 5 factors (baseline)",
            "dropped_factor": None,
            "cagr": base_cagr,
            "sharpe": base_sh,
            "max_drawdown": compute_max_drawdown(base_res.equity_curve["equity"]),
            "trade_count": len(base_res.trades),
            "delta_sharpe": 0.0,
        }
    ]
    for drop_col in FACTOR_COLUMNS:
        keep_cols = [c for c in FACTOR_COLUMNS if c != drop_col]
        res = run_backtest(
            market_df, factors_df, cfg, entry_threshold, exit_threshold, start_date, end_date, active_cols=keep_cols
        )
        sh = compute_sharpe(res.equity_curve["daily_return"].iloc[1:], risk_free_rate=rf)
        rows.append(
            {
                "variant": f"Without {drop_col}",
                "dropped_factor": drop_col,
                "cagr": compute_cagr(res.equity_curve["equity"]),
                "sharpe": sh,
                "max_drawdown": compute_max_drawdown(res.equity_curve["equity"]),
                "trade_count": len(res.trades),
                "delta_sharpe": float(sh - base_sh),
            }
        )
    return pd.DataFrame(rows)


def run_cost_stress_tests(
    market_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    cfg: dict[str, Any],
    entry_threshold: float,
    exit_threshold: float,
    start_date: str,
    end_date: str | None,
) -> pd.DataFrame:
    """Slippage sensitivity at 1x (base 0.05%), 2x, and 3x per side."""
    rf = float(cfg["evaluation"]["risk_free_rate"])
    base_slip = float(cfg["costs"]["slippage_pct"])
    rows = []
    for mult in (1.0, 2.0, 3.0):
        cfg_m = copy.deepcopy(cfg)
        cfg_m["costs"]["slippage_pct"] = base_slip * mult
        res = run_backtest(
            market_df, factors_df, cfg_m, entry_threshold, exit_threshold, start_date, end_date
        )
        rets = res.equity_curve["daily_return"].iloc[1:]
        rows.append(
            {
                "slippage_multiplier": f"{int(mult)}x ({cfg_m['costs']['slippage_pct']:.2%}/side)",
                "final_equity": float(res.equity_curve["equity"].iloc[-1]),
                "cagr": compute_cagr(res.equity_curve["equity"]),
                "sharpe": compute_sharpe(rets, risk_free_rate=rf),
                "max_drawdown": compute_max_drawdown(res.equity_curve["equity"]),
                "total_costs_inr": float(res.trades["costs"].sum()) if not res.trades.empty else 0.0,
            }
        )
    return pd.DataFrame(rows)


def block_bootstrap_ci(daily_returns: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    """Moving-block bootstrap 90% confidence intervals for CAGR and Sharpe(rf=6%)."""
    ecfg = cfg["evaluation"]
    n_runs = int(ecfg["bootstrap_runs"])
    block = int(ecfg["bootstrap_block_size"])
    rf = float(ecfg["risk_free_rate"])
    rng = np.random.default_rng(int(ecfg["seed"]))
    r_arr = daily_returns.dropna().to_numpy(dtype=float)
    n = len(r_arr)
    if n < block:
        return {}

    cagrs, sharpes = [], []
    n_blocks = int(np.ceil(n / block))
    years = n / 252.0
    for _ in range(n_runs):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        sample = np.concatenate([r_arr[s : s + block] for s in starts])[:n]
        eq_ratio = float(np.prod(1.0 + sample))
        cagrs.append(float(eq_ratio ** (1.0 / years) - 1.0) if eq_ratio > 0 else -1.0)
        sharpes.append(compute_sharpe(pd.Series(sample), risk_free_rate=rf))

    return {
        "n_runs": n_runs,
        "block_size": block,
        "cagr_p05": float(np.percentile(cagrs, 5)),
        "cagr_median": float(np.median(cagrs)),
        "cagr_p95": float(np.percentile(cagrs, 95)),
        "sharpe_p05": float(np.percentile(sharpes, 5)),
        "sharpe_median": float(np.median(sharpes)),
        "sharpe_p95": float(np.percentile(sharpes, 95)),
    }
