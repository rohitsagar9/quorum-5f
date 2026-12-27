"""Phase 0 data pipeline for RELIANCE.NS: Yahoo prices, NSE Bhavcopy audit, and NSE delivery % history."""

from __future__ import annotations

import io
import json
import logging
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
import yfinance as yf
from curl_cffi import requests as cf_requests

logger = logging.getLogger(__name__)

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}
_thread_local = threading.local()


def _get_session() -> cf_requests.Session:
    if not hasattr(_thread_local, "session"):
        s = cf_requests.Session(impersonate="chrome")
        s.headers.update(NSE_HEADERS)
        _thread_local.session = s
    return _thread_local.session


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
    return df


def download_yfinance_series(
    ticker: str, start: str, end: str | None = None
) -> pd.DataFrame:
    df = yf.download(
        ticker, start=start, end=end, progress=False, auto_adjust=False, actions=False
    )
    if df is None or df.empty:
        raise RuntimeError(f"Failed to download {ticker} from Yahoo Finance.")
    return _normalize_yf_df(df)


def fetch_nse_bhavcopy_row(
    date: pd.Timestamp, symbol: str = "RELIANCE", session: cf_requests.Session | None = None
) -> dict[str, float] | None:
    """Fetch official NSE Equity Bhavcopy OHLCV for `symbol` on `date`."""
    sess = session or _get_session()
    ddmmmyyyy = date.strftime("%d%b%Y").upper()
    year = date.strftime("%Y")
    month = date.strftime("%b").upper()
    ddmmyyyy = date.strftime("%d%m%Y")
    yyyymmdd = date.strftime("%Y%m%d")

    candidates = [
        ("udiff", f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"),
        ("legacy", f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{year}/{month}/cm{ddmmmyyyy}bhav.csv.zip"),
        ("legacy", f"https://archives.nseindia.com/content/historical/EQUITIES/{year}/{month}/cm{ddmmmyyyy}bhav.csv.zip"),
        ("sec_full", f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"),
    ]
    for kind, url in candidates:
        try:
            resp = sess.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    bdf = pd.read_csv(zf.open(zf.namelist()[0]))
            else:
                bdf = pd.read_csv(io.StringIO(resp.text))
            bdf.columns = [str(c).strip() for c in bdf.columns]
            if kind == "udiff":
                row = bdf[(bdf["TckrSymb"].astype(str).str.strip() == symbol) & (bdf["SctySrs"].astype(str).str.strip() == "EQ")]
                if row.empty:
                    continue
                rec = row.iloc[0]
                return {
                    "open": float(rec["OpnPric"]), "high": float(rec["HghPric"]),
                    "low": float(rec["LwPric"]), "close": float(rec["ClsPric"]),
                    "volume": float(rec["TtlTradgVol"]),
                }
            if kind == "legacy":
                row = bdf[(bdf["SYMBOL"].astype(str).str.strip() == symbol) & (bdf["SERIES"].astype(str).str.strip() == "EQ")]
                if row.empty:
                    continue
                rec = row.iloc[0]
                return {
                    "open": float(rec["OPEN"]), "high": float(rec["HIGH"]),
                    "low": float(rec["LOW"]), "close": float(rec["CLOSE"]),
                    "volume": float(rec["TOTTRDQTY"]),
                }
            if kind == "sec_full":
                row = bdf[(bdf["SYMBOL"].astype(str).str.strip() == symbol) & (bdf["SERIES"].astype(str).str.strip() == "EQ")]
                if row.empty:
                    continue
                rec = row.iloc[0]
                if "DATE1" in rec.index and pd.to_datetime(str(rec["DATE1"]).strip(), format="%d-%b-%Y", errors="coerce") != date.normalize():
                    continue
                return {
                    "open": float(rec["OPEN_PRICE"]), "high": float(rec["HIGH_PRICE"]),
                    "low": float(rec["LOW_PRICE"]), "close": float(rec["CLOSE_PRICE"]),
                    "volume": float(rec["TTL_TRD_QNTY"]),
                }
        except Exception:
            logger.debug("Skipping unreadable NSE source", exc_info=True)
            continue
    return None


def _parse_mto_text(text: str, symbol: str = "RELIANCE") -> tuple[float, float, float] | None:
    """Parse NSE MTO_*.DAT for (traded_qty, deliverable_qty, delivery_pct)."""
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7 and parts[0] == "20" and parts[2] == symbol and parts[3] == "EQ":
            try:
                return float(parts[4]), float(parts[5]), float(parts[6])
            except ValueError:
                return None
    return None


def _fetch_one_delivery_day(date_str: str, symbol: str = "RELIANCE") -> dict[str, Any]:
    dt = pd.Timestamp(date_str)
    ddmmyyyy = dt.strftime("%d%m%Y")
    sess = _get_session()
    urls = [
        ("mto", f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{ddmmyyyy}.DAT"),
        ("sec_full", f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"),
        ("mto", f"https://archives.nseindia.com/archives/equities/mto/MTO_{ddmmyyyy}.DAT"),
    ]
    saw_rate_limit = False
    for attempt in range(3):
        for kind, url in urls:
            try:
                time.sleep(0.02)
                resp = sess.get(url, timeout=12)
                if resp.status_code in (403, 429):
                    saw_rate_limit = True
                    continue
                if resp.status_code != 200:
                    continue
                if kind == "mto":
                    parsed = _parse_mto_text(resp.text, symbol=symbol)
                    if parsed is not None:
                        return {
                            "date": date_str, "status": "ok", "source": "mto",
                            "nse_traded_qty": parsed[0], "nse_deliv_qty": parsed[1], "delivery_pct": parsed[2],
                        }
                else:
                    bdf = pd.read_csv(io.StringIO(resp.text))
                    bdf.columns = [str(c).strip() for c in bdf.columns]
                    row = bdf[(bdf["SYMBOL"].astype(str).str.strip() == symbol) & (bdf["SERIES"].astype(str).str.strip() == "EQ")]
                    if not row.empty:
                        rec = row.iloc[0]
                        return {
                            "date": date_str, "status": "ok", "source": "sec_full",
                            "nse_traded_qty": float(rec["TTL_TRD_QNTY"]),
                            "nse_deliv_qty": float(rec["DELIV_QTY"]),
                            "delivery_pct": float(rec["DELIV_PER"]),
                        }
            except Exception:
                logger.debug("Skipping unreadable NSE source", exc_info=True)
                continue
        if saw_rate_limit:
            time.sleep(0.5 * (attempt + 1))
    return {
        "date": date_str,
        "status": "rate_limited" if saw_rate_limit else "missing",
        "source": "",
        "nse_traded_qty": float("nan"),
        "nse_deliv_qty": float("nan"),
        "delivery_pct": float("nan"),
    }


def download_delivery_history(
    trading_dates: list[pd.Timestamp], cache_path: Path, symbol: str = "RELIANCE"
) -> pd.DataFrame:
    """Download NSE delivery % for `trading_dates` with checkpointing; never fabricate missing data."""
    if cache_path.exists():
        existing = pd.read_csv(cache_path)
        done_map = {
            row["date"]: row.to_dict()
            for _, row in existing.iterrows()
            if row.get("status") == "ok" and pd.notna(row.get("delivery_pct"))
        }
    else:
        done_map = {}

    todo = [d.strftime("%Y-%m-%d") for d in trading_dates if d.strftime("%Y-%m-%d") not in done_map]
    print(f"NSE delivery cache: {len(done_map)} already ok, {len(todo)} remaining to fetch...")

    if todo:
        results: dict[str, dict[str, Any]] = dict(done_map)
        rate_limited = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_fetch_one_delivery_day, d, symbol): d for d in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                results[rec["date"]] = rec
                if rec["status"] == "rate_limited":
                    rate_limited += 1
                if i % 250 == 0 or i == len(todo):
                    pd.DataFrame(results.values()).sort_values("date").to_csv(cache_path, index=False)
                    print(f"  Delivery progress: {i}/{len(todo)} fetched (rate_limited={rate_limited})")
        out_df = pd.DataFrame(results.values()).sort_values("date")
        out_df.to_csv(cache_path, index=False)
    else:
        out_df = pd.DataFrame(done_map.values()).sort_values("date")

    out_df["date"] = pd.to_datetime(out_df["date"])
    return out_df.set_index("date").sort_index()


def resolve_flat_and_zero_volume(
    stock_df: pd.DataFrame, symbol: str = "RELIANCE"
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Verify flat/zero-volume Yahoo bars against NSE Bhavcopy: patch open trading days or drop exchange holidays."""
    df = stock_df.copy()
    df["volume"] = df["volume"].astype(float)
    flat = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    vol0 = df["volume"] <= 0
    bad_dates = list(df.index[flat | vol0])
    log: list[dict[str, Any]] = []
    sess = _get_session()

    for dt in bad_dates:
        nse_bar = fetch_nse_bhavcopy_row(dt, symbol=symbol, session=sess)
        if nse_bar is None or nse_bar["volume"] <= 0:
            # Exchange closed (e.g., election holiday carried forward by Yahoo) -> drop non-trading bar
            df = df.drop(index=dt)
            log.append({"date": dt.strftime("%Y-%m-%d"), "action": "dropped_holiday_or_unverified"})
            continue

        # Compute corporate-action adjustment ratio between Yahoo scale and raw NSE Bhavcopy scale
        loc = df.index.get_loc(dt)
        ratio = 1.0
        for nb_offset in (-1, 1, -2, 2):
            nb_idx = loc + nb_offset
            if 0 <= nb_idx < len(df.index):
                nb_dt = df.index[nb_idx]
                nb_nse = fetch_nse_bhavcopy_row(nb_dt, symbol=symbol, session=sess)
                if nb_nse and nb_nse["close"] > 0:
                    ratio = float(df.loc[nb_dt, "close"]) / float(nb_nse["close"])
                    break

        for col in ("open", "high", "low", "close"):
            df.loc[dt, col] = nse_bar[col] * ratio
        df.loc[dt, "adj_close"] = nse_bar["close"] * ratio
        df.loc[dt, "volume"] = nse_bar["volume"] / ratio if ratio > 0 else nse_bar["volume"]
        log.append({
            "date": dt.strftime("%Y-%m-%d"),
            "action": "patched_from_nse_bhavcopy",
            "scale_ratio": round(ratio, 6),
            "nse_close": nse_bar["close"],
            "nse_volume": nse_bar["volume"],
        })

    return df, log


def _fetch_nse_index_row(
    date: pd.Timestamp, session: cf_requests.Session | None = None
) -> tuple[float | None, float | None]:
    """Fetch official NSE daily closing values for (NIFTY 50, INDIA VIX) from NSE archives."""
    sess = session or _get_session()
    ddmmyyyy = date.strftime("%d%m%Y")
    ddmmyy = date.strftime("%d%m%y")
    nifty_val: float | None = None
    vix_val: float | None = None

    for base in ("https://nsearchives.nseindia.com", "https://archives.nseindia.com"):
        try:
            r = sess.get(f"{base}/content/indices/ind_close_all_{ddmmyyyy}.csv", timeout=12)
            if r.status_code == 200:
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = [str(c).strip() for c in df.columns]
                names = df["Index Name"].astype(str).str.strip().str.upper()
                n_row = df[names.isin({"NIFTY 50", "CNX NIFTY", "S&P CNX NIFTY"})]
                v_row = df[names == "INDIA VIX"]
                if not n_row.empty:
                    nifty_val = float(n_row.iloc[0]["Closing Index Value"])
                if not v_row.empty:
                    vix_val = float(v_row.iloc[0]["Closing Index Value"])
                if nifty_val is not None or vix_val is not None:
                    return nifty_val, vix_val
        except Exception:
            logger.debug("Skipping unreadable NSE source", exc_info=True)
            continue

    # Pre-mid-2012 fallback: NSE PR zip contains Pr{ddmmyy}.csv with S&P CNX Nifty close.
    # Parse line-by-line because later equity rows in legacy Pr CSVs can contain unescaped commas.
    for base in ("https://nsearchives.nseindia.com", "https://archives.nseindia.com"):
        try:
            r = sess.get(f"{base}/archives/equities/bhavcopy/pr/PR{ddmmyy}.zip", timeout=12)
            if r.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    pr_name = next((n for n in zf.namelist() if n.lower().startswith("pr") and n.lower().endswith(".csv")), None)
                    if pr_name:
                        text = zf.open(pr_name).read().decode("latin1", errors="ignore")
                        for line in text.splitlines()[1:40]:
                            parts = [p.strip() for p in line.split(",")]
                            if len(parts) >= 7 and parts[1].upper() in {"NIFTY 50", "CNX NIFTY", "S&P CNX NIFTY"}:
                                nifty_val = float(parts[6])
                                return nifty_val, vix_val
        except Exception:
            logger.debug("Skipping unreadable NSE source", exc_info=True)
            continue
    return nifty_val, vix_val


def audit_corporate_actions(
    stock_df: pd.DataFrame, symbol: str = "RELIANCE"
) -> list[dict[str, Any]]:
    """Audit Yahoo RELIANCE.NS continuity and adjustment ratios against NSE Bhavcopy around major corporate actions."""
    events = [
        ("2017_bonus_1to1", ["2017-09-06", "2017-09-07", "2017-09-08"]),
        ("2020_rights_issue", ["2020-05-12", "2020-05-13", "2020-05-14"]),
        ("2023_jiofin_demerger", ["2023-07-19", "2023-07-20", "2023-07-21"]),
        ("2024_bonus_1to1", ["2024-10-25", "2024-10-28", "2024-10-29"]),
    ]
    sess = _get_session()
    audit: list[dict[str, Any]] = []
    for ev_name, dates in events:
        for d in dates:
            dt = pd.Timestamp(d)
            nse_bar = fetch_nse_bhavcopy_row(dt, symbol=symbol, session=sess)
            yf_close = float(stock_df.loc[dt, "close"]) if dt in stock_df.index else None
            yf_adj = float(stock_df.loc[dt, "adj_close"]) if dt in stock_df.index else None
            ratio = (yf_close / nse_bar["close"]) if (yf_close and nse_bar and nse_bar["close"] > 0) else None
            audit.append({
                "event": ev_name,
                "date": d,
                "yf_close": round(yf_close, 4) if yf_close else None,
                "yf_adj_close": round(yf_adj, 4) if yf_adj else None,
                "nse_raw_close": nse_bar["close"] if nse_bar else None,
                "yf_to_nse_ratio": round(ratio, 6) if ratio else None,
            })
    return audit


def run_phase0(config_path: str | Path = "config.yaml", force_refresh: bool = False) -> dict[str, Any]:
    cfg = load_config(config_path)
    dcfg = cfg["data"]
    cache_dir = Path(dcfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    start = dcfg["price_start_date"]
    end = dcfg["end_date"]
    deliv_start = dcfg["delivery_start_date"]

    rel_raw_path = cache_dir / "reliance_raw.csv"
    rel_clean_path = cache_dir / "reliance.csv"
    nsei_path = cache_dir / "nsei.csv"
    vix_path = cache_dir / "indiavix.csv"
    deliv_path = cache_dir / "nse_delivery_raw.csv"
    merged_path = cache_dir / "market_dataset.csv"
    report_path = cache_dir / "phase0_report.json"

    if force_refresh or not rel_raw_path.exists():
        rel_raw = download_yfinance_series(dcfg["stock_ticker"], start, end)
        rel_raw.to_csv(rel_raw_path)
    else:
        rel_raw = pd.read_csv(rel_raw_path, parse_dates=["date"]).set_index("date")
        if end:
            rel_raw = rel_raw[rel_raw.index < pd.Timestamp(end)]

    if force_refresh or not nsei_path.exists():
        nsei_df = download_yfinance_series(dcfg["benchmark_ticker"], start, end)
        nsei_df.to_csv(nsei_path)
    else:
        nsei_df = pd.read_csv(nsei_path, parse_dates=["date"]).set_index("date")
        if end:
            nsei_df = nsei_df[nsei_df.index < pd.Timestamp(end)]

    if force_refresh or not vix_path.exists():
        vix_df = download_yfinance_series(dcfg["vix_ticker"], start, end)
        vix_df.to_csv(vix_path)
    else:
        vix_df = pd.read_csv(vix_path, parse_dates=["date"]).set_index("date")
        if end:
            vix_df = vix_df[vix_df.index < pd.Timestamp(end)]

    rel_clean, flat_vol0_log = resolve_flat_and_zero_volume(rel_raw, symbol=dcfg["nse_symbol"])
    rel_clean.to_csv(rel_clean_path)

    corp_audit = audit_corporate_actions(rel_clean, symbol=dcfg["nse_symbol"])

    deliv_dates = list(rel_clean.index[rel_clean.index >= pd.Timestamp(deliv_start)])
    deliv_df = download_delivery_history(deliv_dates, deliv_path, symbol=dcfg["nse_symbol"])

    merged = rel_clean[["open", "high", "low", "close", "volume"]].copy()
    merged["nifty_close"] = nsei_df["close"].reindex(merged.index)
    merged["vix_close"] = vix_df["close"].reindex(merged.index)
    merged["delivery_pct"] = deliv_df["delivery_pct"].reindex(merged.index)

    # Backfill missing index days (e.g. Jan 1 New Year / Muhurat / Budget Sat omitted by Yahoo)
    # strictly from official NSE daily index archives (never forward-filled or fabricated).
    idx_patch_log: list[dict[str, Any]] = []
    sess = _get_session()
    need_idx = merged.index[merged["nifty_close"].isna() | merged["vix_close"].isna()]
    for dt in need_idx:
        nse_nifty, nse_vix = _fetch_nse_index_row(dt, session=sess)
        entry: dict[str, Any] = {"date": dt.strftime("%Y-%m-%d")}
        if pd.isna(merged.loc[dt, "nifty_close"]) and nse_nifty is not None:
            merged.loc[dt, "nifty_close"] = nse_nifty
            entry["nifty_close_nse"] = nse_nifty
        if pd.isna(merged.loc[dt, "vix_close"]) and nse_vix is not None:
            merged.loc[dt, "vix_close"] = nse_vix
            entry["vix_close_nse"] = nse_vix
        if len(entry) > 1:
            idx_patch_log.append(entry)

    # Persist NSE-backfilled index closes into cache CSVs so fresh clones reproduce offline
    if idx_patch_log:
        for row in idx_patch_log:
            ts = pd.Timestamp(row["date"])
            if "nifty_close_nse" in row:
                nsei_df.loc[ts, "close"] = row["nifty_close_nse"]
            if "vix_close_nse" in row:
                vix_df.loc[ts, "close"] = row["vix_close_nse"]
        nsei_df.sort_index().to_csv(nsei_path)
        vix_df.sort_index().to_csv(vix_path)

    # Gate checks (evaluate from 2012-01-02+; never fabricate missing data)
    sub = merged.loc["2012-01-02":].copy()
    ret = merged["close"].pct_change().abs()
    extreme_moves = [d.strftime("%Y-%m-%d") for d in merged.index[ret > 0.15]]
    flat_remaining = int(((merged["open"] == merged["high"]) & (merged["high"] == merged["low"]) & (merged["low"] == merged["close"])).sum())
    vol0_remaining = int((merged["volume"] <= 0).sum())
    dup_dates = int(merged.index.duplicated().sum())

    missing_cols = {
        col: [d.strftime("%Y-%m-%d") for d in sub.index[sub[col].isna()]]
        for col in ("open", "high", "low", "close", "volume", "nifty_close", "vix_close", "delivery_pct")
    }

    gates = {
        "duplicate_dates": dup_dates == 0,
        "flat_bars_zero": flat_remaining == 0,
        "volume_positive": vol0_remaining == 0,
        "no_unexplained_moves_gt_15pct": len(extreme_moves) == 0,
        "no_missing_ohclv_2012_plus": all(len(missing_cols[c]) == 0 for c in ("open", "high", "low", "close", "volume")),
        "no_missing_nifty_2012_plus": len(missing_cols["nifty_close"]) == 0,
        "no_missing_vix_2012_plus": len(missing_cols["vix_close"]) == 0,
        "no_missing_delivery_2012_plus": len(missing_cols["delivery_pct"]) == 0,
    }

    report = {
        "rows_total": len(merged),
        "rows_2012_plus": len(sub),
        "date_min": merged.index.min().strftime("%Y-%m-%d"),
        "date_max": merged.index.max().strftime("%Y-%m-%d"),
        "flat_and_zero_vol_resolution": flat_vol0_log,
        "nse_index_backfill_count": len(idx_patch_log),
        "corporate_action_audit": corp_audit,
        "extreme_moves_gt_15pct": extreme_moves,
        "flat_remaining": flat_remaining,
        "vol0_remaining": vol0_remaining,
        "missing_counts_2012_plus": {k: len(v) for k, v in missing_cols.items()},
        "missing_dates_sample_2012_plus": {k: v[:20] for k, v in missing_cols.items() if v},
        "gates": gates,
        "all_phase0_gates_passed": all(gates.values()),
    }

    merged.to_csv(merged_path)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate RELIANCE.NS merged dataset integrity from 2012-01-02 onward."""
    if df.index.has_duplicates:
        raise ValueError("Dataset contains duplicate dates.")
    if not df.index.is_monotonic_increasing:
        raise ValueError("Dataset dates are not strictly increasing.")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be strictly positive.")
    if (df["volume"] <= 0).any():
        bad = [d.strftime("%Y-%m-%d") for d in df.index[df["volume"] <= 0][:5]]
        raise ValueError(f"Zero or negative volume bars found (sample: {bad})")

    flat = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    if flat.any():
        bad = [d.strftime("%Y-%m-%d") for d in df.index[flat][:5]]
        raise ValueError(f"Flat OHLC bars found (sample: {bad})")

    extreme = df.index[df["close"].pct_change().abs() > 0.15]
    if len(extreme) > 0:
        raise ValueError(f"Unexplained daily moves > 15% on: {[d.strftime('%Y-%m-%d') for d in extreme]}")

    sub = df.loc["2012-01-02":]
    for col in ("open", "high", "low", "close", "volume", "nifty_close", "vix_close", "delivery_pct"):
        if sub[col].isna().any():
            raise ValueError(f"Column '{col}' contains {int(sub[col].isna().sum())} NaN values from 2012-01-02+.")
    if ((sub["delivery_pct"] < 0) | (sub["delivery_pct"] > 100)).any():
        raise ValueError("delivery_pct values must lie in [0, 100].")


def load_cached_dataset(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """Load validated merged market dataset from cache without network calls if already built."""
    cfg = load_config(config_path)
    merged_path = Path(cfg["data"]["cache_dir"]) / "market_dataset.csv"
    if not merged_path.exists():
        run_phase0(config_path, force_refresh=False)
    df = pd.read_csv(merged_path, parse_dates=["date"]).set_index("date")
    end = cfg["data"].get("end_date")
    if end:
        df = df[df.index < pd.Timestamp(end)]
    validate_dataset(df)
    return df


if __name__ == "__main__":
    rep = run_phase0("config.yaml", force_refresh=False)
    print(json.dumps(rep, indent=2))
