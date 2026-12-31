"""
Module: parquet_store_engine.py
Screener V2 Blueprint Sections 2 & 3:
  - Tier-1 Sorted Multi-Ticker OHLCV Parquet Store (`data/ohlcv_daily.parquet`, `data/ohlcv_intraday.parquet`)
    sorted strictly by `(ticker, date)` for Polars / DuckDB row-group pushdown skipping
  - Tier-2 Compact Precomputed Snapshot (`data/screener_snapshot.parquet`, `data/screener_funnel_meta.json`)
  - Incremental Candle Appends with Date/Ticker deduplication + Atomic Parquet Writes (`os.replace`)
  - Native Polars vectorized technical indicator helpers (`EMA`, `14D ATR`, `30W Dist`)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import polars as pl
    HAS_POLARS = True
except Exception:  # pragma: no cover
    pl = None  # type: ignore[assignment]
    HAS_POLARS = False

try:
    import duckdb
    HAS_DUCKDB = True
except Exception:  # pragma: no cover
    duckdb = None  # type: ignore[assignment]
    HAS_DUCKDB = False

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DAILY_1D_DIR = DATA_DIR / "1d"
DAILY_MULTI_PARQUET = DATA_DIR / "ohlcv_daily.parquet"
INTRA_MULTI_PARQUET = DATA_DIR / "ohlcv_intraday.parquet"
SCREENER_SNAPSHOT_PARQUET = DATA_DIR / "screener_snapshot.parquet"
MARKET_BREADTH_AD_PARQUET = DATA_DIR / "market_breadth_ad.parquet"
FUNNEL_META_JSON = DATA_DIR / "screener_funnel_meta.json"


def _clean_symbol(sym: str) -> str:
    return str(sym or "").replace(".NS", "").strip().upper()


def atomic_write_parquet(df: Any, target_path: Path | str) -> Path:
    """Atomically write a Pandas or Polars DataFrame to Parquet using `os.replace()`."""
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.{int(time.time() * 1000)}.tmp.parquet")
    try:
        if HAS_POLARS and pl is not None and isinstance(df, pl.DataFrame):
            df.write_parquet(str(tmp_path), compression="zstd")
        elif HAS_POLARS and pl is not None and isinstance(df, pd.DataFrame):
            try:
                pl.from_pandas(df).write_parquet(str(tmp_path), compression="zstd")
            except Exception:
                df.to_parquet(tmp_path, index=False)
        elif isinstance(df, pd.DataFrame):
            df.to_parquet(tmp_path, index=False)
        else:
            pd.DataFrame(df).to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return path


def atomic_write_json(payload: Dict[str, Any], target_path: Path | str) -> Path:
    """Atomically write JSON metadata using `os.replace()`."""
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.{int(time.time() * 1000)}.tmp.json")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return path


def _normalize_single_ohlcv_frame(ticker: str, df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a single-ticker OHLCV DataFrame into canonical `[ticker, date, Open, High, Low, Close, Volume]`."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    work = df.copy()
    if isinstance(work.columns, pd.MultiIndex):
        lvl0 = [str(c).strip().capitalize() for c in work.columns.get_level_values(0)]
        lvl1 = [str(c).strip().capitalize() for c in work.columns.get_level_values(-1)]
        if any(c in ("Open", "High", "Low", "Close") for c in lvl0):
            work.columns = work.columns.get_level_values(0)
        else:
            work.columns = work.columns.get_level_values(-1)

    rename_map = {}
    for col in work.columns:
        cl = str(col).strip().lower()
        if cl == "open":
            rename_map[col] = "Open"
        elif cl == "high":
            rename_map[col] = "High"
        elif cl == "low":
            rename_map[col] = "Low"
        elif cl == "close":
            rename_map[col] = "Close"
        elif cl == "volume":
            rename_map[col] = "Volume"
        elif cl in ("date", "datetime", "timestamp"):
            rename_map[col] = "date"
    if rename_map:
        work = work.rename(columns=rename_map)

    if "date" not in work.columns:
        work = work.reset_index()
        idx_col = work.columns[0]
        work = work.rename(columns={idx_col: "date"})

    if not all(c in work.columns for c in ("Open", "High", "Low", "Close")):
        return pd.DataFrame()

    dt_series = pd.to_datetime(work["date"], errors="coerce")
    if getattr(dt_series.dt, "tz", None) is not None:
        dt_series = dt_series.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    work["date"] = dt_series
    work["ticker"] = _clean_symbol(ticker)
    for col in ("Open", "High", "Low", "Close"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    if "Volume" in work.columns:
        work["Volume"] = pd.to_numeric(work["Volume"], errors="coerce").fillna(0.0)
    else:
        work["Volume"] = 0.0

    work = work[["ticker", "date", "Open", "High", "Low", "Close", "Volume"]].dropna(
        subset=["ticker", "date", "Open", "High", "Low", "Close"]
    )
    return work


def upsert_ohlcv_parquet(
    symbol_frames: Dict[str, pd.DataFrame],
    parquet_path: Path | str = DAILY_MULTI_PARQUET,
) -> Path:
    """Incrementally append new candles, deduplicate on `(ticker, date)`, sort by `(ticker, date)`,
    and write atomically with `os.replace()`.
    """
    path = Path(parquet_path)
    parts: List[pd.DataFrame] = []
    for sym, df in (symbol_frames or {}).items():
        norm = _normalize_single_ohlcv_frame(sym, df)
        if not norm.empty:
            parts.append(norm)

    if not parts:
        if path.exists():
            return path
        empty_df = pd.DataFrame(columns=["ticker", "date", "Open", "High", "Low", "Close", "Volume"])
        return atomic_write_parquet(empty_df, path)

    new_df = pd.concat(parts, ignore_index=True)

    existing_df = pd.DataFrame()
    if path.exists():
        try:
            if HAS_POLARS and pl is not None:
                existing_df = pl.read_parquet(str(path)).to_pandas()
            else:
                existing_df = pd.read_parquet(path)
        except Exception:
            existing_df = pd.DataFrame()

    if not existing_df.empty:
        existing_df["date"] = pd.to_datetime(existing_df["date"], errors="coerce")
        existing_df["ticker"] = existing_df["ticker"].astype(str).str.upper().str.strip()
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.dropna(subset=["ticker", "date", "Close"])
    combined = combined.drop_duplicates(subset=["ticker", "date"], keep="last")
    combined = combined.sort_values(by=["ticker", "date"], ascending=[True, True]).reset_index(drop=True)

    return atomic_write_parquet(combined, path)


def get_last_cached_dates(
    symbols: Optional[Iterable[str]] = None,
    parquet_path: Path | str = DAILY_MULTI_PARQUET,
) -> Dict[str, pd.Timestamp]:
    """Return latest cached candle timestamp per ticker using Polars lazy scan / DuckDB pushdown."""
    path = Path(parquet_path)
    if not path.exists():
        return {}
    clean_filter = {_clean_symbol(s) for s in symbols} if symbols else None
    try:
        if HAS_POLARS and pl is not None:
            lf = pl.scan_parquet(str(path))
            if clean_filter:
                lf = lf.filter(pl.col("ticker").is_in(list(clean_filter)))
            agg_df = lf.group_by("ticker").agg(pl.col("date").max().alias("max_date")).collect()
            return {
                str(r["ticker"]): pd.Timestamp(r["max_date"])
                for r in agg_df.to_dicts()
                if r.get("max_date") is not None
            }
        if HAS_DUCKDB and duckdb is not None:
            con = duckdb.connect(":memory:")
            rows = con.execute(
                "SELECT ticker, MAX(date) AS max_date FROM read_parquet(?) GROUP BY ticker",
                [str(path)],
            ).fetchall()
            con.close()
            out = {str(t): pd.Timestamp(d) for t, d in rows if d is not None}
            if clean_filter:
                out = {k: v for k, v in out.items() if k in clean_filter}
            return out
        pdf = pd.read_parquet(path, columns=["ticker", "date"])
        if pdf.empty:
            return {}
        pdf["ticker"] = pdf["ticker"].astype(str).str.upper().str.strip()
        if clean_filter:
            pdf = pdf[pdf["ticker"].isin(clean_filter)]
        grp = pdf.groupby("ticker")["date"].max()
        return {str(k): pd.Timestamp(v) for k, v in grp.items() if pd.notna(v)}
    except Exception:
        pass
    return {}


def load_ticker_history_lazy(
    ticker: str,
    parquet_path: Path | str = DAILY_MULTI_PARQUET,
    max_bars: Optional[int] = None,
    engine: str = "polars",
    allow_1d_fallback: bool = True,
) -> pd.DataFrame:
    """Lazily load OHLCV history for ONE ticker via Polars `scan_parquet()` or DuckDB SQL pushdown.

    Because `parquet_path` is sorted by `(ticker, date)`, row-group statistics skip directly to
    the requested ticker without loading the full multi-ticker dataset into RAM.
    """
    sym = _clean_symbol(ticker)
    path = Path(parquet_path)
    df_out = pd.DataFrame()

    if path.exists():
        try:
            eng = str(engine or "polars").strip().lower()
            if eng == "duckdb" and HAS_DUCKDB and duckdb is not None:
                con = duckdb.connect(":memory:")
                q = (
                    "SELECT date, Open, High, Low, Close, Volume "
                    "FROM read_parquet(?) WHERE ticker = ? ORDER BY date ASC"
                )
                df_out = con.execute(q, [str(path), sym]).df()
                con.close()
            elif HAS_POLARS and pl is not None:
                lf = (
                    pl.scan_parquet(str(path))
                    .filter(pl.col("ticker") == sym)
                    .sort("date")
                    .select(["date", "Open", "High", "Low", "Close", "Volume"])
                )
                df_out = lf.collect().to_pandas()
            elif HAS_DUCKDB and duckdb is not None:
                con = duckdb.connect(":memory:")
                df_out = con.execute(
                    "SELECT date, Open, High, Low, Close, Volume FROM read_parquet(?) WHERE ticker = ? ORDER BY date ASC",
                    [str(path), sym],
                ).df()
                con.close()
            else:
                pdf = pd.read_parquet(path)
                df_out = pdf[pdf["ticker"].astype(str).str.upper() == sym][
                    ["date", "Open", "High", "Low", "Close", "Volume"]
                ].sort_values("date")
        except Exception:
            df_out = pd.DataFrame()

    if df_out.empty and allow_1d_fallback:
        per_ticker = DAILY_1D_DIR / f"{sym}.parquet"
        if per_ticker.exists():
            try:
                raw_1d = pd.read_parquet(per_ticker)
                norm = _normalize_single_ohlcv_frame(sym, raw_1d)
                if not norm.empty:
                    df_out = norm[["date", "Open", "High", "Low", "Close", "Volume"]].sort_values("date")
            except Exception:
                df_out = pd.DataFrame()

    if df_out.empty:
        return pd.DataFrame()

    df_out["date"] = pd.to_datetime(df_out["date"], errors="coerce")
    df_out = df_out.dropna(subset=["date"]).set_index("date").sort_index()
    df_out.index.name = "Date"
    if max_bars is not None and int(max_bars) > 0:
        df_out = df_out.tail(int(max_bars))
    return df_out


def compute_vectorized_indicators_polars(df_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute vectorized EMA(20/50), ATR(14), ATR%(14D), and Vol_SMA(20) using Polars expressions."""
    if df_ohlcv is None or not isinstance(df_ohlcv, pd.DataFrame) or df_ohlcv.empty:
        return pd.DataFrame()
    work = df_ohlcv.copy()
    has_dt_index = isinstance(work.index, pd.DatetimeIndex)
    idx_backup = work.index
    work_reset = work.reset_index()

    if HAS_POLARS and pl is not None:
        try:
            pl_df = pl.from_pandas(work_reset)
            pl_df = pl_df.with_columns(
                pl.col("Close").shift(1).alias("_prev_c"),
                (pl.col("High") - pl.col("Low")).alias("_hl"),
                (pl.col("High") - pl.col("Close").shift(1)).abs().alias("_hc"),
                (pl.col("Low") - pl.col("Close").shift(1)).abs().alias("_lc"),
            ).with_columns(
                pl.max_horizontal(["_hl", "_hc", "_lc"]).alias("_tr")
            ).with_columns(
                pl.col("Close").ewm_mean(span=20, adjust=False).alias("ema_20"),
                pl.col("Close").ewm_mean(span=50, adjust=False).alias("ema_50"),
                pl.col("_tr").rolling_mean(window_size=14, min_samples=1).alias("atr_14"),
                pl.col("Volume").rolling_mean(window_size=20, min_samples=1).alias("vol_sma_20"),
            ).with_columns(
                pl.when(pl.col("Close") > 0)
                .then((pl.col("atr_14") / pl.col("Close")) * 100.0)
                .otherwise(0.0)
                .alias("atr_pct_14")
            ).drop(["_prev_c", "_hl", "_hc", "_lc", "_tr"])
            out = pl_df.to_pandas()
            first_col = out.columns[0]
            if has_dt_index:
                out.index = idx_backup
                if first_col in ("index", "Date", "date"):
                    out = out.drop(columns=[first_col])
            return out
        except Exception:
            pass

    # Pure pandas fallback
    prev_c = work["Close"].shift(1)
    tr = pd.concat(
        [work["High"] - work["Low"], (work["High"] - prev_c).abs(), (work["Low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    work["ema_20"] = work["Close"].ewm(span=20, adjust=False).mean()
    work["ema_50"] = work["Close"].ewm(span=50, adjust=False).mean()
    work["atr_14"] = tr.rolling(14, min_periods=1).mean()
    work["vol_sma_20"] = work["Volume"].rolling(20, min_periods=1).mean()
    work["atr_pct_14"] = np.where(work["Close"] > 0, (work["atr_14"] / work["Close"]) * 100.0, 0.0)
    return work


def save_screener_snapshot(
    df_snapshot: pd.DataFrame,
    meta: Optional[Dict[str, Any]] = None,
    parquet_path: Path | str = SCREENER_SNAPSHOT_PARQUET,
    meta_path: Path | str = FUNNEL_META_JSON,
) -> Tuple[Path, Path]:
    """Atomically write compact Stage 0-2 Screener Snapshot Parquet + Funnel JSON metadata."""
    df_save = df_snapshot.copy() if isinstance(df_snapshot, pd.DataFrame) else pd.DataFrame()
    if "Symbol" in df_save.columns and "ticker" not in df_save.columns:
        df_save["ticker"] = df_save["Symbol"].astype(str).str.upper().str.strip()
    elif "ticker" in df_save.columns and "Symbol" not in df_save.columns:
        df_save["Symbol"] = df_save["ticker"].astype(str).str.upper().str.strip()

    # Strip object columns that contain complex non-scalar dicts/DataFrames before Parquet serialization
    drop_complex: List[str] = []
    for col in df_save.columns:
        if df_save[col].dtype == object and not df_save[col].empty:
            sample = df_save[col].dropna().head(3).tolist()
            if any(isinstance(v, (dict, list, tuple, pd.DataFrame, pd.Series)) for v in sample):
                drop_complex.append(col)
    if drop_complex:
        df_save = df_save.drop(columns=drop_complex)

    pq_out = atomic_write_parquet(df_save, parquet_path)

    clean_meta: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if k in ("intraday_cache", "daily_cache"):
            continue
        clean_meta[k] = v
    clean_meta["snapshot_rows"] = int(len(df_save))
    clean_meta["snapshot_updated_at"] = pd.Timestamp.utcnow().isoformat()
    clean_meta["snapshot_size_kb"] = round(pq_out.stat().st_size / 1024.0, 2) if pq_out.exists() else 0.0
    json_out = atomic_write_json(clean_meta, meta_path)
    return pq_out, json_out


def load_screener_snapshot(
    parquet_path: Path | str = SCREENER_SNAPSHOT_PARQUET,
    meta_path: Path | str = FUNNEL_META_JSON,
    use_polars: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load precomputed Screener Snapshot Parquet (< 10 ms) + Funnel/Breadth metadata."""
    pq_path = Path(parquet_path)
    m_path = Path(meta_path)
    meta: Dict[str, Any] = {}
    if m_path.exists():
        try:
            meta = json.loads(m_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    if not pq_path.exists():
        return pd.DataFrame(), meta
    try:
        if use_polars and HAS_POLARS and pl is not None:
            df = pl.read_parquet(str(pq_path)).to_pandas()
        else:
            df = pd.read_parquet(pq_path)
        return df, meta
    except Exception:
        return pd.DataFrame(), meta
