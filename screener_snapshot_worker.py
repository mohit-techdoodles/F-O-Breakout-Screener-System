"""
Module: screener_snapshot_worker.py
Screener V2 Blueprint Section 2 & 3: Decoupled Background Snapshot Worker.

Runs standalone (`--once` or `--daemon` via APScheduler every 15 minutes):
  1. Incrementally appends latest daily & intraday candles into sorted `(ticker, date)`
     Parquet stores (`data/ohlcv_daily.parquet`, `data/ohlcv_intraday.parquet`) via atomic `os.replace()`.
  2. Executes Stage 0 (Dual 30W SMA + Sector Rotation + Breadth), Stage 1 (MTF, Darvas Numba,
     BB/KC Squeeze, Fibs, Money Zone, Stage 3), and Stage 2 (Risk Layer & Master Confluence).
  3. Writes compact `data/screener_snapshot.parquet` + `data/screener_funnel_meta.json` atomically
     so the Streamlit Leaderboard renders in < 10 ms without running full-universe compute in-process.
"""

from __future__ import annotations

import argparse
import datetime
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

import dual_30w_sma_gatekeeper_engine
import confluence_screener_engine
import fno_derivatives_risk_layer
import master_confluence_dedup
import parquet_store_engine
import screener_v2_engine
import sector_rotation_engine
import stage3_52w_high_50ema_short_engine
import swing_optimization_filters
import weinstein_ad_breadth_engine
from fo_stocks import TOP_30_LIQUID, get_fo_universe

try:
    from apscheduler.schedulers.blocking import BlockingScheduler
    HAS_APSCHEDULER = True
except Exception:  # pragma: no cover
    BlockingScheduler = None  # type: ignore[assignment]
    HAS_APSCHEDULER = False


def _slice_per_symbol(raw_df: pd.DataFrame, syms: List[str], period_fn=None) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
        return out
    single = len(syms) == 1
    for s in syms:
        yf_sym = screener_v2_engine.get_yf_symbol(s)
        sub = screener_v2_engine._slice_ticker_frame(raw_df, yf_sym, single_ticker_universe=single)
        if sub is not None and not sub.empty:
            out[s] = sub
    return out


def build_screener_snapshot_once(
    universe_symbols: Optional[List[str]] = None,
    timeframe: str = "5m",
    benchmark_key: str = "Nifty Total Market (750 Stocks proxy - Nifty 500)",
    stage0_primary_regime: str = "Bullish > 30W SMA",
    stage0_strict_align: bool = True,
    stage0_require_slope: bool = dual_30w_sma_gatekeeper_engine.DEFAULT_REQUIRE_SLOPE,
    stage0_slope_threshold_pct: float = dual_30w_sma_gatekeeper_engine.DEFAULT_SLOPE_THRESHOLD_PCT,
    df_1y_override: Optional[pd.DataFrame] = None,
    df_intra_override: Optional[pd.DataFrame] = None,
    df_bench_override: Optional[pd.DataFrame] = None,
    sector_gates_override: Optional[Dict[str, Dict[str, Any]]] = None,
    rot_summary_override: Optional[pd.DataFrame] = None,
    snapshot_path: Path | str = parquet_store_engine.SCREENER_SNAPSHOT_PARQUET,
    meta_path: Path | str = parquet_store_engine.FUNNEL_META_JSON,
    daily_multi_path: Path | str = parquet_store_engine.DAILY_MULTI_PARQUET,
    intra_multi_path: Path | str = parquet_store_engine.INTRA_MULTI_PARQUET,
    market_breadth_ad_path: Path | str = getattr(
        parquet_store_engine,
        "MARKET_BREADTH_AD_PARQUET",
        parquet_store_engine.DATA_DIR / "market_breadth_ad.parquet",
    ),
    persist_ohlcv: bool = True,
) -> Dict[str, Any]:
    """Execute Stage 0-2 across universe and atomically persist `screener_snapshot.parquet`."""
    t0 = time.perf_counter()
    syms = [
        str(s).replace(".NS", "").strip().upper()
        for s in (universe_symbols or get_fo_universe())
        if screener_v2_engine.sanitize_symbol(str(s))
    ]

    df_1y = df_1y_override if df_1y_override is not None else screener_v2_engine.fetch_daily_1y_data_v2(syms)
    df_intra = (
        df_intra_override
        if df_intra_override is not None
        else screener_v2_engine.fetch_intraday_data_v2(syms, timeframe=timeframe)
    )
    df_bench = (
        df_bench_override
        if df_bench_override is not None
        else swing_optimization_filters.fetch_benchmark_daily_data(benchmark_key)
    )

    if persist_ohlcv:
        d_map = _slice_per_symbol(df_1y, syms)
        if d_map:
            parquet_store_engine.upsert_ohlcv_parquet(d_map, parquet_path=daily_multi_path)
        i_map = _slice_per_symbol(df_intra, syms)
        if i_map:
            parquet_store_engine.upsert_ohlcv_parquet(i_map, parquet_path=intra_multi_path)

    s0_gates = (
        sector_gates_override
        if sector_gates_override is not None
        else dual_30w_sma_gatekeeper_engine.get_or_compute_sector_30w_gates(
            require_slope=stage0_require_slope,
            slope_threshold_pct=stage0_slope_threshold_pct,
        )
    )

    raw_df, base_meta = screener_v2_engine.fetch_universe_data_v2(
        syms,
        timeframe=timeframe,
        df_1y=df_1y,
        df_intraday=df_intra,
        df_benchmark=df_bench,
        benchmark_name=benchmark_key,
        stage0_primary_regime=stage0_primary_regime,
        stage0_strict_align=stage0_strict_align,
        stage0_require_slope=stage0_require_slope,
        stage0_slope_threshold_pct=stage0_slope_threshold_pct,
        stage0_sector_gates=s0_gates,
    )

    all_df, bull_df, bear_df, stats = screener_v2_engine.apply_screener_v2_filters(
        raw_df, bypass_52w_proximity=True
    )
    all_df = screener_v2_engine.ensure_decimal_columns(all_df)

    rot_df = rot_summary_override
    if rot_df is None:
        try:
            rot_res = sector_rotation_engine.run_sector_rotation_pipeline(
                benchmark_ticker="^CRSLDX",
                require_30w_slope=stage0_require_slope,
                slope_threshold_pct=stage0_slope_threshold_pct,
            )
            rot_df = rot_res.get("summary_df", pd.DataFrame())
        except Exception:
            rot_df = pd.DataFrame()
    if rot_df is not None and not rot_df.empty and not all_df.empty:
        all_df = sector_rotation_engine.annotate_stocks_with_sector_rotation(all_df, rot_df, symbol_col="Symbol")

    # Stage 0 Weight-of-Evidence: Compute active NSE F&O Advance-Decline Breadth & atomic market_breadth_ad.parquet
    try:
        ad_daily_cache = dict(base_meta.get("daily_cache", {}) or {})
        if not ad_daily_cache and df_1y is not None and not df_1y.empty:
            ad_daily_cache = _slice_per_symbol(df_1y, get_fo_universe())
        _, ad_summary = weinstein_ad_breadth_engine.build_and_save_market_breadth_ad(
            universe_symbols=get_fo_universe(),
            daily_cache=ad_daily_cache,
            daily_parquet_path=daily_multi_path,
            output_path=market_breadth_ad_path,
        )
        base_meta["market_breadth"] = weinstein_ad_breadth_engine.merge_ad_breadth_into_market_breadth(
            base_meta.get("market_breadth"),
            ad_summary,
        )
    except Exception:
        pass

    if not all_df.empty:
        all_df = fno_derivatives_risk_layer.enrich_screener_v2_with_risk_layer(
            all_df,
            daily_cache=base_meta.get("daily_cache", {}),
            market_breadth_info=base_meta.get("market_breadth"),
        )
        all_df = stage3_52w_high_50ema_short_engine.annotate_stage3_confluence_and_risk(all_df)
        all_df = master_confluence_dedup.enrich_master_confluence_df(all_df)
        all_df = confluence_screener_engine.enrich_confluence_playbook_df(
            all_df, daily_cache=base_meta.get("daily_cache", {})
        )

    hc_count = 0
    low_conf_list: List[Dict[str, Any]] = []
    if not all_df.empty and "Master_Confluence_Score" in all_df.columns:
        hc_mask = pd.to_numeric(all_df["Master_Confluence_Score"], errors="coerce").fillna(0.0) >= 65.0
        hc_count = int(hc_mask.sum())
        for _, lr in all_df.loc[~hc_mask].head(60).iterrows():
            low_conf_list.append({
                "Symbol": str(lr.get("Symbol", "")),
                "Parent_Sector": str(lr.get("Parent_Sector", "UNKNOWN")),
                "Master_Confluence_Score": float(lr.get("Master_Confluence_Score", 0.0) or 0.0),
                "Reason": "Score < 65 High-Confluence threshold",
            })

    funnel_meta = {
        **{k: v for k, v in base_meta.items() if k not in ("intraday_cache", "daily_cache")},
        "stats": stats,
        "funnel_counts": {
            "total_fno": int(base_meta.get("total_universe_count", len(syms))),
            "cleared_sectors": int(base_meta.get("stage0a_passed_count", len(syms))),
            "aligned_30w": int(base_meta.get("stage0b_passed_count", len(all_df))),
            "high_confluence": hc_count,
        },
        "low_confluence_excluded": low_conf_list,
        "snapshot_params": {
            "universe_choice": "Full F&O Universe (180+)" if len(syms) > 50 else "Custom Subset",
            "universe_symbols_count": int(len(syms)),
            "timeframe": timeframe,
            "stage0_primary_regime": stage0_primary_regime,
            "stage0_strict_align": stage0_strict_align,
            "stage0_require_slope": stage0_require_slope,
            "stage0_slope_threshold_pct": stage0_slope_threshold_pct,
            "stage0_bypass_early_dist": False,
        },
    }

    pq_out, json_out = parquet_store_engine.save_screener_snapshot(
        all_df, funnel_meta, parquet_path=snapshot_path, meta_path=meta_path
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "status": "OK",
        "rows": int(len(all_df)),
        "high_confluence": hc_count,
        "elapsed_ms": elapsed_ms,
        "snapshot_path": str(pq_out),
        "meta_path": str(json_out),
        "size_kb": round(pq_out.stat().st_size / 1024.0, 2) if pq_out.exists() else 0.0,
    }


def run_daemon(
    interval_minutes: int = 15,
    top30_only: bool = False,
    timeframe: str = "5m",
) -> None:
    """Run periodic 15-minute background snapshot updates using APScheduler (with loop fallback)."""
    syms = TOP_30_LIQUID if top30_only else get_fo_universe()

    def _tick() -> None:
        now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")
        res = build_screener_snapshot_once(universe_symbols=syms, timeframe=timeframe)
        print(f"[snapshot_worker {now_ist}] rows={res['rows']} hc={res['high_confluence']} size={res['size_kb']}KB time={res['elapsed_ms']}ms")

    _tick()
    if HAS_APSCHEDULER and BlockingScheduler is not None:
        sched = BlockingScheduler(timezone=ZoneInfo("Asia/Kolkata"))
        sched.add_job(_tick, "interval", minutes=max(1, int(interval_minutes)), max_instances=1)
        sched.start()
    else:  # pragma: no cover
        while True:
            time.sleep(max(60, int(interval_minutes) * 60))
            _tick()


def main() -> None:
    parser = argparse.ArgumentParser(description="Screener V2 Background Parquet Snapshot Worker")
    parser.add_argument("--once", action="store_true", help="Build snapshot once and exit.")
    parser.add_argument("--daemon", action="store_true", help="Run continuously every 15 minutes via APScheduler.")
    parser.add_argument("--interval-min", type=int, default=15, help="Interval minutes in daemon mode (default 15).")
    parser.add_argument("--top30", action="store_true", help="Build Top 30 Liquid F&O instead of full 180+ universe.")
    parser.add_argument("--timeframe", default="5m", choices=["5m", "15m"])
    args = parser.parse_args()

    if args.daemon:
        run_daemon(interval_minutes=args.interval_min, top30_only=args.top30, timeframe=args.timeframe)
    else:
        syms = TOP_30_LIQUID if args.top30 else get_fo_universe()
        res = build_screener_snapshot_once(universe_symbols=syms, timeframe=args.timeframe)
        print(res)


if __name__ == "__main__":
    main()
