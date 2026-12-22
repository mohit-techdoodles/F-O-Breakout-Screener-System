"""
Module: darvas_box_engine.py
Developer Specification: Darvas Box Breakout & Consolidation Module (Screener V2)

Implements:
  - Strict zero-lookahead Darvas Box state machine (`SEEK_TOP` -> `SEEK_BOT` -> `LOCKED`)
    requiring `confirm_bars` consecutive non-breaching candles before locking `Box_Top`
    and `Box_Bottom` (never backfilled onto prior candles).
  - Volume-validated breakouts/breakdowns (`Volume >= vol_mult * SMA(Volume, 20)`):
    `FORMING`, `INSIDE_BOX`, `BREAKOUT`, `BREAKOUT_LOW_VOL`, `BREAKDOWN`, `BREAKDOWN_LOW_VOL`.
  - Box Tightness (`darvas_height_pct`), Coiling proximity (`dist_to_top_pct <= 1.5%`),
    structural Stop-Loss (`darvas_bottom` / `darvas_top`), and Box-anchored Fibonacci
    extensions (`1.272` and `1.618`).
  - Multi-Timeframe (Daily, 1H, 15m) + Section 4 Screener V2 Confluence Matrix
    (BB/KC First Fire GREY, 52W High <= 5%, Money Zone PD_VAH / Weekly VAH ±0.5%,
    Fibonacci Targets, Sector Rotation Quadrant alignment).
  - Plotly horizontal-vertical shaded box overlay (`add_darvas_overlay`) with `line_shape="hv"`.
  - Zero look-ahead `t+1 Open` historical backtest helper.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

try:
    from numba import njit as _numba_njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover - fallback when numba is unavailable
    HAS_NUMBA = False

    def _numba_njit(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap

DEFAULT_CONFIRM_BARS: int = 3
DEFAULT_VOL_MULT: float = 1.5
DEFAULT_MAX_BOX_HEIGHT_DAILY: float = 8.0
DEFAULT_MAX_BOX_HEIGHT_1H: float = 2.5
DEFAULT_COILING_DIST_PCT: float = 1.5


@_numba_njit(cache=True)
def compute_darvas_state_numba(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    confirm_bars: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled non-repainting Darvas Box state machine operating on NumPy arrays.

    State codes: `0=SEARCH`, `1=LOCKED (INSIDE_BOX)`, `2=BREAKOUT`, `-2=BREAKDOWN`.
    """
    n = len(close)
    box_top = np.full(n, np.nan)
    box_bot = np.full(n, np.nan)
    state = np.zeros(n, dtype=np.int8)
    if n <= 1:
        return box_top, box_bot, state

    cand_hi = high[0]
    hi_bars = 0
    cand_lo = low[0]
    lo_bars = 0
    phase = 0  # 0=SEEK_TOP, 1=SEEK_BOT, 2=LOCKED
    active_top = np.nan
    active_bot = np.nan

    for i in range(1, n):
        h = high[i]
        l = low[i]
        c = close[i]

        if phase == 0:
            if h > cand_hi:
                cand_hi = h
                hi_bars = 0
            else:
                hi_bars += 1
                if hi_bars >= confirm_bars:
                    active_top = cand_hi
                    cand_lo = l
                    lo_bars = 0
                    phase = 1
        elif phase == 1:
            if h > active_top:
                cand_hi = h
                hi_bars = 0
                active_top = np.nan
                active_bot = np.nan
                phase = 0
            elif l < cand_lo:
                cand_lo = l
                lo_bars = 0
            else:
                lo_bars += 1
                if lo_bars >= confirm_bars:
                    active_bot = cand_lo
                    phase = 2

        if phase == 2:
            box_top[i] = active_top
            box_bot[i] = active_bot
            if c > active_top:
                state[i] = 2
                active_top = np.nan
                active_bot = np.nan
                cand_hi = h
                hi_bars = 0
                phase = 0
            elif c < active_bot:
                state[i] = -2
                active_top = np.nan
                active_bot = np.nan
                cand_hi = h
                hi_bars = 0
                phase = 0
            else:
                state[i] = 1

    return box_top, box_bot, state


def _standardize_ohlcv(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Normalizes MultiIndex/case-variant OHLCV columns into Open/High/Low/Close/Volume."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lvl0 = [str(x).strip().capitalize() for x in out.columns.get_level_values(0)]
        lvl1 = [str(x).strip().capitalize() for x in out.columns.get_level_values(-1)]
        if any(c in ("Open", "High", "Low", "Close") for c in lvl0):
            out.columns = out.columns.get_level_values(0)
        elif any(c in ("Open", "High", "Low", "Close") for c in lvl1):
            out.columns = out.columns.get_level_values(-1)
        else:
            out.columns = out.columns.get_level_values(0)

    rename_map = {}
    for col in out.columns:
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
    if rename_map:
        out = out.rename(columns=rename_map)

    if not all(c in out.columns for c in ("Open", "High", "Low", "Close")):
        return pd.DataFrame()
    for col in ("Open", "High", "Low", "Close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "Volume" in out.columns:
        out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)
    else:
        out["Volume"] = 0.0
    return out.dropna(subset=["Open", "High", "Low", "Close"]).copy()


def _resample_to_1h(df_intra: Optional[pd.DataFrame]) -> pd.DataFrame:
    clean = _standardize_ohlcv(df_intra)
    if clean.empty or not isinstance(clean.index, pd.DatetimeIndex):
        return pd.DataFrame()
    return (
        clean.resample("60min")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna(subset=["Close"])
    )


def compute_darvas_box(
    df: Optional[pd.DataFrame],
    confirm_bars: int = DEFAULT_CONFIRM_BARS,
    vol_mult: float = DEFAULT_VOL_MULT,
    max_box_height_pct: Optional[float] = DEFAULT_MAX_BOX_HEIGHT_DAILY,
) -> pd.DataFrame:
    """
    Computes non-repainting Darvas Box levels (`darvas_top`, `darvas_bottom`),
    volume-validated states (`darvas_state`), tightness (`darvas_height_pct`),
    coiling proximity (`dist_to_top_pct`), structural Stop-Loss, and Box Fib targets.
    """
    out = _standardize_ohlcv(df)
    if out.empty:
        return pd.DataFrame()

    cb = max(2, min(5, int(confirm_bars)))
    vm = max(0.5, float(vol_mult))
    n = len(out)

    highs = out["High"].values.astype(float)
    lows = out["Low"].values.astype(float)
    closes = out["Close"].values.astype(float)
    vols = out["Volume"].values.astype(float)
    vol_sma = pd.Series(vols, index=out.index).rolling(20, min_periods=1).mean().values

    box_top, box_bottom, state_codes = compute_darvas_state_numba(highs, lows, closes, cb)

    locked_mask = state_codes != 0
    rng = np.where(locked_mask, np.maximum(0.0, box_top - box_bottom), np.nan)
    h_pct = np.where(locked_mask & (box_bottom > 0), ((box_top - box_bottom) / box_bottom) * 100.0, np.nan)
    d_top = np.where(locked_mask & (closes > 0), ((box_top - closes) / closes) * 100.0, np.nan)
    height_pct_arr = np.round(h_pct, 2)
    dist_top_arr = np.round(d_top, 2)

    if max_box_height_pct is None:
        tight_ok_arr = locked_mask.copy()
    else:
        tight_ok_arr = locked_mask & np.isfinite(h_pct) & (h_pct <= float(max_box_height_pct))

    vol_ok = np.isfinite(vol_sma) & (vol_sma > 0) & (vols >= vm * vol_sma)
    is_bo = state_codes == 2
    is_bd = state_codes == -2
    is_in = state_codes == 1

    box_state = np.full(n, "FORMING", dtype=object)
    box_state[is_in] = "INSIDE_BOX"
    box_state[is_bo & vol_ok] = "BREAKOUT"
    box_state[is_bo & (~vol_ok)] = "BREAKOUT_LOW_VOL"
    box_state[is_bd & vol_ok] = "BREAKDOWN"
    box_state[is_bd & (~vol_ok)] = "BREAKDOWN_LOW_VOL"

    coiling_arr = is_in & np.isfinite(d_top) & (d_top >= 0.0) & (d_top <= DEFAULT_COILING_DIST_PCT)

    sl_arr = np.full(n, np.nan, dtype=float)
    sl_arr[is_in | is_bo] = box_bottom[is_in | is_bo]
    sl_arr[is_bd] = box_top[is_bd]

    t1_arr = np.full(n, np.nan, dtype=float)
    t2_arr = np.full(n, np.nan, dtype=float)
    t1_arr[is_in | is_bo] = np.round(box_bottom[is_in | is_bo] + 1.272 * rng[is_in | is_bo], 2)
    t2_arr[is_in | is_bo] = np.round(box_bottom[is_in | is_bo] + 1.618 * rng[is_in | is_bo], 2)
    t1_arr[is_bd] = np.round(box_top[is_bd] - 1.272 * rng[is_bd], 2)
    t2_arr[is_bd] = np.round(box_top[is_bd] - 1.618 * rng[is_bd], 2)

    out["darvas_top"] = np.round(box_top, 2)
    out["darvas_bottom"] = np.round(box_bottom, 2)
    out["darvas_state"] = box_state.tolist()
    out["darvas_height_pct"] = height_pct_arr
    out["dist_to_top_pct"] = dist_top_arr
    out["darvas_tight_ok"] = tight_ok_arr.astype(bool)
    out["darvas_coiling"] = coiling_arr.astype(bool)
    out["darvas_sl"] = np.round(sl_arr, 2)
    out["darvas_t1_1272"] = t1_arr
    out["darvas_t2_1618"] = t2_arr
    vol_ratio = np.divide(vols, vol_sma, out=np.zeros_like(vols, dtype=float), where=np.isfinite(vol_sma) & (vol_sma > 0))
    out["darvas_vol_ratio"] = np.round(vol_ratio, 2)
    return out


def enrich_darvas_upgrades(
    df: Optional[pd.DataFrame],
    retest_window: int = 3,
    trap_window: int = 2,
    retest_tol: float = 0.005,
    wick_ratio_min: float = 0.40,
    trap_vol_mult: float = 1.2,
) -> pd.DataFrame:
    """
    Spec Part I (`darvas_structural_upgrades`):
    Runs directly on top of `compute_darvas_box()` output to compute:
      - 1.1 Stacked Box ("Staircase") Detector (`STACKED_UP`, `STACKED_DOWN`, `OVERLAP`, `NONE`)
      - 1.2 Breakout-Retest Scanner (`RETEST_HOLD_LONG`, `RETEST_HOLD_SHORT`)
      - 1.3 Failed Breakout ("Darvas Trap") Counter-Signal (`DARVAS_TRAP_SHORT`, `DARVAS_TRAP_LONG`)
    Also emits `darvas_upgrade_target` and `darvas_upgrade_sl` for secondary entries/reversions.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    if "darvas_state" not in df.columns:
        out = compute_darvas_box(df)
    else:
        out = df.copy()
    if out.empty:
        return out

    n = len(out)
    opens = out["Open"].values.astype(float)
    highs = out["High"].values.astype(float)
    lows = out["Low"].values.astype(float)
    closes = out["Close"].values.astype(float)
    vols = out["Volume"].values.astype(float) if "Volume" in out.columns else np.zeros(n, dtype=float)
    vol_sma = pd.Series(vols, index=out.index).rolling(20, min_periods=1).mean().values

    states = out["darvas_state"].astype(str).tolist()
    tops = out["darvas_top"].values.astype(float)
    bots = out["darvas_bottom"].values.astype(float)

    stack_state = ["NONE"] * n
    upgrade_signal = ["NONE"] * n
    upgrade_sl = np.full(n, np.nan, dtype=float)
    upgrade_target = np.full(n, np.nan, dtype=float)

    prev_top, prev_bot = np.nan, np.nan
    curr_box_stack = "NONE"
    last_break_dir: Optional[str] = None
    last_break_idx = -999
    broken_top, broken_bot = np.nan, np.nan

    for i in range(1, n):
        st = states[i]
        prev_st = states[i - 1]
        c_top = tops[i]
        c_bot = bots[i]

        # 1.1 Stacked Box ("Staircase") check when a new box locks
        if st != "FORMING" and prev_st == "FORMING":
            if pd.notna(prev_top) and pd.notna(prev_bot) and pd.notna(c_top) and pd.notna(c_bot):
                if c_bot >= prev_top:
                    curr_box_stack = "STACKED_UP"
                elif c_top <= prev_bot:
                    curr_box_stack = "STACKED_DOWN"
                else:
                    curr_box_stack = "OVERLAP"
            else:
                curr_box_stack = "NONE"
            prev_top, prev_bot = c_top, c_bot
            # Fresh locked box supersedes stale break windows cleanly
            last_break_dir = None

        if st != "FORMING":
            stack_state[i] = curr_box_stack
        else:
            curr_box_stack = "NONE"

        # 1.4 Record fresh breakout/breakdown anchor (Spec Section 1.4)
        if st in ("BREAKOUT", "BREAKOUT_LOW_VOL"):
            last_break_dir, last_break_idx = "LONG", i
            broken_top, broken_bot = c_top, c_bot
            continue
        elif st in ("BREAKDOWN", "BREAKDOWN_LOW_VOL"):
            last_break_dir, last_break_idx = "SHORT", i
            broken_top, broken_bot = c_top, c_bot
            continue

        if last_break_dir is None or pd.isna(broken_top) or pd.isna(broken_bot):
            continue

        bars_since = i - last_break_idx
        o_i, h_i, l_i, c_i = opens[i], highs[i], lows[i], closes[i]
        rng = h_i - l_i
        v_i, v_avg = vols[i], vol_sma[i]
        trap_vol_ok = bool(pd.notna(v_avg) and v_avg > 0 and v_i >= trap_vol_mult * v_avg)

        # 1.3 Darvas Trap Counter-Signal (within `trap_window` bars)
        if 1 <= bars_since <= trap_window and trap_vol_ok:
            if last_break_dir == "LONG" and c_i < broken_top:
                upgrade_signal[i] = "DARVAS_TRAP_SHORT"
                upgrade_target[i] = round(float(broken_bot), 2)
                upgrade_sl[i] = round(float(h_i), 2)
                last_break_dir = None
                continue
            elif last_break_dir == "SHORT" and c_i > broken_bottom_val(broken_bot):
                upgrade_signal[i] = "DARVAS_TRAP_LONG"
                upgrade_target[i] = round(float(broken_top), 2)
                upgrade_sl[i] = round(float(l_i), 2)
                last_break_dir = None
                continue

        # 1.2 Breakout-Retest Scanner (within `retest_window` bars)
        if 1 <= bars_since <= retest_window and rng > 0:
            if last_break_dir == "LONG":
                tested = l_i <= broken_top * (1.0 + retest_tol)
                closed_above = c_i > broken_top
                lower_wick_ratio = (min(o_i, c_i) - l_i) / rng
                if tested and closed_above and lower_wick_ratio >= wick_ratio_min:
                    upgrade_signal[i] = "RETEST_HOLD_LONG"
                    upgrade_sl[i] = round(float(l_i), 2)
                    box_rng = max(0.0, broken_top - broken_bot)
                    upgrade_target[i] = round(float(broken_bot + 1.618 * box_rng), 2)
            elif last_break_dir == "SHORT":
                tested = h_i >= broken_bot * (1.0 - retest_tol)
                closed_below = c_i < broken_bot
                upper_wick_ratio = (h_i - max(o_i, c_i)) / rng
                if tested and closed_below and upper_wick_ratio >= wick_ratio_min:
                    upgrade_signal[i] = "RETEST_HOLD_SHORT"
                    upgrade_sl[i] = round(float(h_i), 2)
                    box_rng = max(0.0, broken_top - broken_bot)
                    upgrade_target[i] = round(float(broken_top - 1.618 * box_rng), 2)

    out["darvas_stack_state"] = stack_state
    out["darvas_upgrade_signal"] = upgrade_signal
    out["darvas_upgrade_sl"] = upgrade_sl
    out["darvas_upgrade_target"] = upgrade_target
    return out


def broken_bottom_val(val: float) -> float:
    return float(val)


def extract_latest_darvas_snapshot(df_darvas: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Extracts clean latest-bar snapshot scalars from an enriched Darvas Box DataFrame."""
    if df_darvas is None or df_darvas.empty:
        return {
            "darvas_top": np.nan,
            "darvas_bottom": np.nan,
            "darvas_state": "FORMING",
            "darvas_stack_state": "NONE",
            "darvas_upgrade_signal": "NONE",
            "darvas_upgrade_sl": np.nan,
            "darvas_upgrade_target": np.nan,
            "darvas_height_pct": np.nan,
            "dist_to_top_pct": np.nan,
            "darvas_tight_ok": False,
            "darvas_coiling": False,
            "darvas_sl": np.nan,
            "darvas_t1_1272": np.nan,
            "darvas_t2_1618": np.nan,
            "darvas_vol_ratio": 0.0,
        }
    last = df_darvas.iloc[-1]
    return {
        "darvas_top": round(float(last["darvas_top"]), 2) if pd.notna(last.get("darvas_top")) else np.nan,
        "darvas_bottom": round(float(last["darvas_bottom"]), 2) if pd.notna(last.get("darvas_bottom")) else np.nan,
        "darvas_state": str(last.get("darvas_state", "FORMING")),
        "darvas_stack_state": str(last.get("darvas_stack_state", "NONE")),
        "darvas_upgrade_signal": str(last.get("darvas_upgrade_signal", "NONE")),
        "darvas_upgrade_sl": round(float(last["darvas_upgrade_sl"]), 2) if pd.notna(last.get("darvas_upgrade_sl")) else np.nan,
        "darvas_upgrade_target": round(float(last["darvas_upgrade_target"]), 2) if pd.notna(last.get("darvas_upgrade_target")) else np.nan,
        "darvas_height_pct": round(float(last["darvas_height_pct"]), 2) if pd.notna(last.get("darvas_height_pct")) else np.nan,
        "dist_to_top_pct": round(float(last["dist_to_top_pct"]), 2) if pd.notna(last.get("dist_to_top_pct")) else np.nan,
        "darvas_tight_ok": bool(last.get("darvas_tight_ok", False)),
        "darvas_coiling": bool(last.get("darvas_coiling", False)),
        "darvas_sl": round(float(last["darvas_sl"]), 2) if pd.notna(last.get("darvas_sl")) else np.nan,
        "darvas_t1_1272": round(float(last["darvas_t1_1272"]), 2) if pd.notna(last.get("darvas_t1_1272")) else np.nan,
        "darvas_t2_1618": round(float(last["darvas_t2_1618"]), 2) if pd.notna(last.get("darvas_t2_1618")) else np.nan,
        "darvas_vol_ratio": round(float(last.get("darvas_vol_ratio", 0.0)), 2),
    }


def evaluate_darvas_multi_timeframe(
    df_intra: Optional[pd.DataFrame],
    df_daily: Optional[pd.DataFrame],
    ltp: Optional[float] = None,
    h52: Optional[float] = None,
    pd_vah: Optional[float] = None,
    curr_w_vah: Optional[float] = None,
    bb_kc_dot_d: str = "GREY",
    confirm_bars: int = DEFAULT_CONFIRM_BARS,
    vol_mult: float = DEFAULT_VOL_MULT,
    max_box_height_daily: Optional[float] = DEFAULT_MAX_BOX_HEIGHT_DAILY,
    max_box_height_1h: Optional[float] = DEFAULT_MAX_BOX_HEIGHT_1H,
) -> Dict[str, Any]:
    """
    Runs Darvas Box + Structural Upgrades across Daily (1D), 1-Hour (1H), and 15-Minute (15m)
    timeframes and evaluates Section 4 Screener V2 Confluence Matrix rules.
    """
    df_1h = _resample_to_1h(df_intra)

    d_daily = enrich_darvas_upgrades(
        compute_darvas_box(df_daily, confirm_bars=confirm_bars, vol_mult=vol_mult, max_box_height_pct=max_box_height_daily)
    )
    d_1h = enrich_darvas_upgrades(
        compute_darvas_box(df_1h, confirm_bars=confirm_bars, vol_mult=vol_mult, max_box_height_pct=max_box_height_1h)
    )
    d_15m = enrich_darvas_upgrades(
        compute_darvas_box(df_intra, confirm_bars=confirm_bars, vol_mult=vol_mult, max_box_height_pct=max_box_height_1h)
    )

    sn_d = extract_latest_darvas_snapshot(d_daily)
    sn_1h = extract_latest_darvas_snapshot(d_1h)
    sn_15m = extract_latest_darvas_snapshot(d_15m)

    px = ltp
    if (px is None or np.isnan(px)) and df_daily is not None and not df_daily.empty:
        px = float(df_daily["Close"].iloc[-1])

    any_breakout = any(sn["darvas_state"] == "BREAKOUT" for sn in (sn_d, sn_1h, sn_15m))
    any_breakdown = any(sn["darvas_state"] == "BREAKDOWN" for sn in (sn_d, sn_1h, sn_15m))
    any_coiling = any(sn["darvas_coiling"] for sn in (sn_d, sn_1h, sn_15m))
    any_retest = any(str(sn["darvas_upgrade_signal"]).startswith("RETEST_HOLD_") for sn in (sn_d, sn_1h, sn_15m))
    any_trap = any(str(sn["darvas_upgrade_signal"]).startswith("DARVAS_TRAP_") for sn in (sn_d, sn_1h, sn_15m))

    # Choose primary active box (prefer Daily active/broken, else 1H, else 15m)
    active_snap = sn_d if pd.notna(sn_d["darvas_top"]) else (
        sn_1h if pd.notna(sn_1h["darvas_top"]) else sn_15m
    )

    # Section 4 Confluence Matrix Rules
    conf_tags: List[str] = []

    # 1. BB/KC Squeeze First Fire (GREY dot) + Darvas BREAKOUT
    conf_bbkc = bool(str(bb_kc_dot_d).upper() == "GREY" and any_breakout)
    if conf_bbkc:
        conf_tags.append("BB/KC Fire (GREY)")

    # 2. Within 5% of 52W High ("Blue Sky") + BREAKOUT
    conf_52w = False
    if any_breakout and px is not None and not np.isnan(px) and h52 is not None and pd.notna(h52) and float(h52) > 0:
        if px >= float(h52) * 0.95:
            conf_52w = True
            conf_tags.append("52W High <=5%")

    # 3. Money Zone: darvas_top within +-0.5% of Prev_Day_VAH or Prev/Curr_Week_VAH
    conf_mz = False
    top_px = active_snap["darvas_top"]
    if pd.notna(top_px) and top_px > 0:
        for lbl, vah_val in (("PD_VAH", pd_vah), ("Week_VAH", curr_w_vah)):
            if vah_val is not None and pd.notna(vah_val) and float(vah_val) > 0:
                if abs(float(top_px) - float(vah_val)) / float(vah_val) <= 0.005:
                    conf_mz = True
                    conf_tags.append(f"MZ {lbl} ±0.5%")
                    break

    summary_parts: List[str] = []
    for lbl, sn in (("D", sn_d), ("1H", sn_1h), ("15m", sn_15m)):
        st_val = sn["darvas_state"]
        upg_val = sn["darvas_upgrade_signal"]
        stk_val = sn["darvas_stack_state"]
        if upg_val != "NONE":
            summary_parts.append(f"{lbl}:{upg_val}")
        elif st_val in ("BREAKOUT", "BREAKDOWN", "BREAKOUT_LOW_VOL", "BREAKDOWN_LOW_VOL"):
            tag_s = f"{st_val}({stk_val})" if stk_val in ("STACKED_UP", "STACKED_DOWN") else st_val
            summary_parts.append(f"{lbl}:{tag_s}")
        elif sn["darvas_coiling"]:
            summary_parts.append(f"{lbl}:COIL({sn['dist_to_top_pct']:.1f}%)")
        elif st_val == "INSIDE_BOX":
            tag_s = f"BOX({stk_val})" if stk_val != "NONE" else "BOX"
            summary_parts.append(f"{lbl}:{tag_s}")
    summary_str = " | ".join(summary_parts) if summary_parts else "FORMING"

    return {
        "darvas_top_d": sn_d["darvas_top"],
        "darvas_bottom_d": sn_d["darvas_bottom"],
        "darvas_state_d": sn_d["darvas_state"],
        "darvas_stack_state_d": sn_d["darvas_stack_state"],
        "darvas_upgrade_signal_d": sn_d["darvas_upgrade_signal"],
        "darvas_upgrade_sl_d": sn_d["darvas_upgrade_sl"],
        "darvas_upgrade_target_d": sn_d["darvas_upgrade_target"],
        "darvas_height_pct_d": sn_d["darvas_height_pct"],
        "darvas_dist_top_pct_d": sn_d["dist_to_top_pct"],
        "darvas_tight_ok_d": sn_d["darvas_tight_ok"],
        "darvas_coiling_d": sn_d["darvas_coiling"],
        "darvas_sl_d": sn_d["darvas_sl"],
        "darvas_t1_d": sn_d["darvas_t1_1272"],
        "darvas_t2_d": sn_d["darvas_t2_1618"],
        "darvas_vol_ratio_d": sn_d["darvas_vol_ratio"],
        "darvas_top_1h": sn_1h["darvas_top"],
        "darvas_bottom_1h": sn_1h["darvas_bottom"],
        "darvas_state_1h": sn_1h["darvas_state"],
        "darvas_stack_state_1h": sn_1h["darvas_stack_state"],
        "darvas_upgrade_signal_1h": sn_1h["darvas_upgrade_signal"],
        "darvas_height_pct_1h": sn_1h["darvas_height_pct"],
        "darvas_dist_top_pct_1h": sn_1h["dist_to_top_pct"],
        "darvas_tight_ok_1h": sn_1h["darvas_tight_ok"],
        "darvas_coiling_1h": sn_1h["darvas_coiling"],
        "darvas_state_15m": sn_15m["darvas_state"],
        "darvas_stack_state_15m": sn_15m["darvas_stack_state"],
        "darvas_upgrade_signal_15m": sn_15m["darvas_upgrade_signal"],
        "darvas_top_15m": sn_15m["darvas_top"],
        "darvas_bottom_15m": sn_15m["darvas_bottom"],
        "darvas_any_breakout": any_breakout,
        "darvas_any_breakdown": any_breakdown,
        "darvas_any_coiling": any_coiling,
        "darvas_any_retest": any_retest,
        "darvas_any_trap": any_trap,
        "darvas_conf_bbkc": conf_bbkc,
        "darvas_conf_52w": conf_52w,
        "darvas_conf_mz": conf_mz,
        "darvas_confluence_tags": " + ".join(conf_tags) if conf_tags else "None",
        "darvas_confluence_count": len(conf_tags),
        "darvas_state_summary": summary_str,
    }


def annotate_darvas_sector_confluence(df_universe: pd.DataFrame) -> pd.DataFrame:
    """
    Applies Section 4 Sector Rotation Confluence rule once `Sector_Quadrant` is attached:
      - Longs (BREAKOUT / RETEST_HOLD_LONG / DARVAS_TRAP_LONG) aligned in Leading / Improving sectors
      - Shorts (BREAKDOWN / RETEST_HOLD_SHORT / DARVAS_TRAP_SHORT) aligned in Weakening / Lagging sectors
    """
    if df_universe is None or df_universe.empty:
        return df_universe

    out = df_universe.copy()
    if "Sector_Quadrant" not in out.columns or "Darvas_State_D" not in out.columns:
        out["Darvas_Sector_Aligned"] = False
        return out

    bull_sec = out["Sector_Quadrant"].astype(str).isin(["Leading", "Improving"])
    bear_sec = out["Sector_Quadrant"].astype(str).isin(["Weakening", "Lagging"])
    upg_d = out.get("Darvas_Upgrade_Signal_D", pd.Series("NONE", index=out.index)).astype(str)
    upg_1h = out.get("Darvas_Upgrade_Signal_1H", pd.Series("NONE", index=out.index)).astype(str)
    has_brk = (out.get("Darvas_Any_Breakout", False) == True) | upg_d.isin(["RETEST_HOLD_LONG", "DARVAS_TRAP_LONG"]) | upg_1h.isin(["RETEST_HOLD_LONG", "DARVAS_TRAP_LONG"])
    has_bdn = (out.get("Darvas_Any_Breakdown", False) == True) | upg_d.isin(["RETEST_HOLD_SHORT", "DARVAS_TRAP_SHORT"]) | upg_1h.isin(["RETEST_HOLD_SHORT", "DARVAS_TRAP_SHORT"])
    out["Darvas_Sector_Aligned"] = (has_brk & bull_sec) | (has_bdn & bear_sec)
    return out


def add_darvas_overlay(
    fig: go.Figure,
    df: pd.DataFrame,
    row: Optional[int] = 1,
    col: Optional[int] = 1,
) -> go.Figure:
    """
    Spec Section 5.1 Plotly Candlestick Overlay:
    Renders non-repainting Darvas Box boundaries using `line_shape="hv"` step lines
    with a subtle shaded consolidation band between `darvas_top` and `darvas_bottom`.
    """
    if df is None or df.empty or "darvas_top" not in df.columns or "darvas_bottom" not in df.columns:
        return fig

    trace_kw: Dict[str, Any] = {}
    if row is not None and col is not None:
        trace_kw = {"row": row, "col": col}

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["darvas_top"],
            name="Darvas Top",
            mode="lines",
            line=dict(color="#16a34a", width=1.6, dash="dash"),
            line_shape="hv",
            connectgaps=False,
        ),
        **trace_kw,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["darvas_bottom"],
            name="Darvas Bottom",
            mode="lines",
            line=dict(color="#dc2626", width=1.6, dash="dash"),
            line_shape="hv",
            fill="tonexty",
            fillcolor="rgba(148, 163, 184, 0.12)",
            connectgaps=False,
        ),
        **trace_kw,
    )

    if "darvas_upgrade_signal" in df.columns:
        marker_specs = (
            ("RETEST_HOLD_LONG", "Low", 0.994, "triangle-up", "#00E676", "Retest Hold Long"),
            ("RETEST_HOLD_SHORT", "High", 1.006, "triangle-down", "#FF5252", "Retest Hold Short"),
            ("DARVAS_TRAP_LONG", "Low", 0.992, "diamond", "#00E5FF", "Darvas Trap Long"),
            ("DARVAS_TRAP_SHORT", "High", 1.008, "diamond", "#FFA726", "Darvas Trap Short"),
        )
        for sig_name, price_col, mult, sym_shape, col_hex, label in marker_specs:
            mask = df["darvas_upgrade_signal"].astype(str) == sig_name
            if mask.any() and price_col in df.columns:
                sub = df.loc[mask]
                fig.add_trace(
                    go.Scatter(
                        x=sub.index,
                        y=sub[price_col] * mult,
                        name=label,
                        mode="markers",
                        marker=dict(symbol=sym_shape, size=10, color=col_hex, line=dict(width=1, color="#FFFFFF")),
                    ),
                    **trace_kw,
                )
    return fig


def backtest_darvas_box_zero_lookahead(
    df: Optional[pd.DataFrame],
    confirm_bars: int = DEFAULT_CONFIRM_BARS,
    vol_mult: float = DEFAULT_VOL_MULT,
    max_box_height_pct: Optional[float] = DEFAULT_MAX_BOX_HEIGHT_DAILY,
    horizon_bars: int = 15,
) -> Dict[str, Any]:
    """
    Spec Page 5 Backtesting & Execution Safeguard:
    Evaluates `BREAKOUT` / `BREAKDOWN` strictly on bar `t` Close, enters on bar `t+1` Open,
    and exits on structural Stop-Loss (`darvas_bottom` / `darvas_top`), `1.618` target,
    or `horizon_bars` close.
    """
    db = compute_darvas_box(
        df, confirm_bars=confirm_bars, vol_mult=vol_mult, max_box_height_pct=max_box_height_pct
    )
    empty_metrics = {
        "total_trades": 0,
        "win_rate_pct": 0.0,
        "avg_return_pct": 0.0,
        "total_return_pct": 0.0,
        "max_drawdown_pct": 0.0,
    }
    if db.empty or len(db) < 10:
        return {**empty_metrics, "metrics": empty_metrics, "trades_df": pd.DataFrame()}

    opens = db["Open"].values.astype(float)
    highs = db["High"].values.astype(float)
    lows = db["Low"].values.astype(float)
    closes = db["Close"].values.astype(float)
    states = db["darvas_state"].tolist()
    sls = db["darvas_sl"].values.astype(float)
    t2s = db["darvas_t2_1618"].values.astype(float)
    tight_flags = db["darvas_tight_ok"].values.astype(bool)
    dates = db.index

    n = len(db)
    trades: List[float] = []
    rows: List[Dict[str, Any]] = []
    i = 0

    while i < n - 2:
        st_i = states[i]
        is_long = st_i == "BREAKOUT"
        is_short = st_i == "BREAKDOWN"
        if (not is_long and not is_short) or not tight_flags[i]:
            i += 1
            continue

        entry_idx = i + 1
        entry_px = opens[entry_idx]
        if np.isnan(entry_px) or entry_px <= 0:
            i += 1
            continue

        sl_px = sls[i]
        t2_px = t2s[i]
        exit_idx = min(n - 1, entry_idx + max(1, int(horizon_bars)))
        exit_px = closes[exit_idx]
        exit_reason = "Horizon"

        for k in range(entry_idx, exit_idx + 1):
            if is_long:
                if pd.notna(sl_px) and lows[k] <= sl_px:
                    exit_idx, exit_px, exit_reason = k, sl_px, "StopLoss"
                    break
                if pd.notna(t2_px) and highs[k] >= t2_px:
                    exit_idx, exit_px, exit_reason = k, t2_px, "Target_1.618"
                    break
            else:
                if pd.notna(sl_px) and highs[k] >= sl_px:
                    exit_idx, exit_px, exit_reason = k, sl_px, "StopLoss"
                    break
                if pd.notna(t2_px) and lows[k] <= t2_px:
                    exit_idx, exit_px, exit_reason = k, t2_px, "Target_1.618"
                    break

        ret_pct = ((exit_px - entry_px) / entry_px * 100.0) if is_long else ((entry_px - exit_px) / entry_px * 100.0)
        trades.append(ret_pct)
        rows.append({
            "Direction": "LONG" if is_long else "SHORT",
            "Signal_Date": str(dates[i])[:16],
            "Entry_Date": str(dates[entry_idx])[:16],
            "Entry_Open": round(entry_px, 2),
            "SL": round(float(sl_px), 2) if pd.notna(sl_px) else np.nan,
            "Target_1.618": round(float(t2_px), 2) if pd.notna(t2_px) else np.nan,
            "Exit_Date": str(dates[exit_idx])[:16],
            "Exit_Price": round(float(exit_px), 2),
            "Exit_Reason": exit_reason,
            "Return%": round(ret_pct, 2),
        })
        i = exit_idx + 1

    if not trades:
        return {**empty_metrics, "metrics": empty_metrics, "trades_df": pd.DataFrame()}

    arr = np.array(trades, dtype=float)
    wins = int((arr > 0).sum())
    equity = np.cumprod(1.0 + arr / 100.0)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak * 100.0
    metrics = {
        "total_trades": len(trades),
        "win_rate_pct": round(wins / len(trades) * 100.0, 1),
        "avg_return_pct": round(float(arr.mean()), 2),
        "total_return_pct": round(float((equity[-1] - 1.0) * 100.0), 2),
        "max_drawdown_pct": round(float(abs(dd.min())), 2) if len(dd) else 0.0,
    }
    return {**metrics, "metrics": metrics, "trades_df": pd.DataFrame(rows)}
