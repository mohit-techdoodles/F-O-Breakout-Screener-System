"""Master Confluence Scoring & SQLite Alert Deduplication Engine (Part II).

Aggregates Screener V2 modules (Darvas Upgrades, Fibonacci/MoneyZone/Pivot,
BB/KC Squeeze & Momentum, Macro Sector Rotation, Derivatives Risk Layer) into
a 0-100 weighted confluence score, Top 5 Leaderboard, and SQLite cooldown gate
with state-upgrade override.
"""

from __future__ import annotations

import os
import sqlite3
import time
from typing import Any, Dict, Optional

import pandas as pd

DEFAULT_COOLDOWN_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "alert_cooldown.db"
)

STATE_RANK: Dict[str, int] = {
    "NONE": 0,
    "INSIDE_BOX": 1,
    "FORMING": 1,
    "BREAKOUT": 2,
    "BREAKDOWN": 2,
    "BREAKOUT_LOW_VOL": 2,
    "BREAKDOWN_LOW_VOL": 2,
    "RETEST_HOLD_LONG": 3,
    "RETEST_HOLD_SHORT": 3,
    "DARVAS_TRAP_LONG": 3,
    "DARVAS_TRAP_SHORT": 3,
}


def _norm_str(val: Any, default: str = "NONE") -> str:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except Exception:
        pass
    s = str(val).strip()
    return s if s and s.lower() not in ("nan", "none", "null") else default


def _as_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if pd.isna(f) else f
    except Exception:
        return default


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except Exception:
        pass
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in ("true", "1", "yes", "y")


def _infer_direction(row: Dict[str, Any]) -> str:
    """Infer directional bias (LONG / SHORT / NEUTRAL) across structural/momentum fields."""
    upgrade = _norm_str(
        row.get("darvas_upgrade_signal") or row.get("Darvas_Upgrade_Signal_D")
    ).upper()
    if upgrade in ("RETEST_HOLD_LONG", "DARVAS_TRAP_LONG"):
        return "LONG"
    if upgrade in ("RETEST_HOLD_SHORT", "DARVAS_TRAP_SHORT"):
        return "SHORT"

    d_state = _norm_str(row.get("darvas_state") or row.get("Darvas_State_D")).upper()
    if d_state in ("BREAKOUT", "BREAKOUT_LOW_VOL"):
        return "LONG"
    if d_state in ("BREAKDOWN", "BREAKDOWN_LOW_VOL"):
        return "SHORT"

    alert = _norm_str(row.get("alert_trigger") or row.get("BB_KC_Alert_D")).upper()
    if alert == "BULL_SQUEEZE_FIRE":
        return "LONG"
    if alert == "BEAR_SQUEEZE_FIRE":
        return "SHORT"

    mom_color = _norm_str(row.get("BB_KC_Mom_Color_D") or row.get("mom_color")).upper()
    if mom_color in ("BRIGHT_GREEN", "DARK_GREEN"):
        return "LONG"
    if mom_color in ("BRIGHT_RED", "DARK_RED"):
        return "SHORT"

    risk_dir = _norm_str(row.get("Risk_Direction") or row.get("direction")).upper()
    if risk_dir in ("BULLISH", "LONG", "BUY"):
        return "LONG"
    if risk_dir in ("BEARISH", "SHORT", "SELL"):
        return "SHORT"

    if _as_bool(row.get("Is_Inside_Week_GP_Bull")):
        return "LONG"
    if _as_bool(row.get("Is_Inside_Week_GP_Bear")):
        return "SHORT"
    if _as_bool(row.get("Stage3_Active")) or _norm_str(row.get("Stage3_Mode")) in ("MODE_A_IMMEDIATE", "MODE_B_RETEST"):
        return "SHORT"

    return "NEUTRAL"


def evaluate_master_confluence_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Compute 0-100 Master Confluence Score, direction, primary structural state & breakdown.

    Supports both flat spec dict keys (Section 2.3) and full Screener V2 DataFrame rows.
    """
    direction = _infer_direction(row)

    # ---- 1. Structure (30 pts max, -10 penalty for OVERLAP chop) ----
    d_state = _norm_str(row.get("darvas_state") or row.get("Darvas_State_D")).upper()
    d_state_1h = _norm_str(row.get("Darvas_State_1H")).upper()
    upgrade_sig = _norm_str(
        row.get("darvas_upgrade_signal")
        or row.get("Darvas_Upgrade_Signal_D")
        or (row.get("Darvas_Upgrade_Signal_1H") if _norm_str(row.get("Darvas_Upgrade_Signal_1H")) != "NONE" else "NONE")
    ).upper()
    stack_state = _norm_str(
        row.get("darvas_stack_state") or row.get("Darvas_Stack_State_D")
    ).upper()
    if stack_state == "NONE":
        stack_state_1h = _norm_str(row.get("Darvas_Stack_State_1H")).upper()
        if stack_state_1h != "NONE":
            stack_state = stack_state_1h

    inside_week_resolved = (
        _as_bool(row.get("Is_Inside_Week_GP_Bull"))
        or _as_bool(row.get("Is_Inside_Week_GP_Bear"))
        or _as_bool(row.get("inside_week_resolved"))
    )

    structure_pts = 0
    stage3_active = _as_bool(row.get("Stage3_Active")) or _norm_str(row.get("Stage3_Mode")) in ("MODE_A_IMMEDIATE", "MODE_B_RETEST")
    has_break = d_state in ("BREAKOUT", "BREAKDOWN") or d_state_1h in ("BREAKOUT", "BREAKDOWN") or stage3_active
    has_upgrade = upgrade_sig not in ("NONE", "", "FORMING", "INSIDE_BOX")
    if has_break or has_upgrade or inside_week_resolved:
        structure_pts += 20

    if stack_state in ("STACKED_UP", "STACKED_DOWN"):
        if (
            direction == "NEUTRAL"
            or (direction == "LONG" and stack_state == "STACKED_UP")
            or (direction == "SHORT" and stack_state == "STACKED_DOWN")
        ):
            structure_pts += 10
    elif stack_state == "OVERLAP":
        structure_pts -= 10

    # ---- 2. Location (25 pts max) ----
    location_pts = 0
    is_gp_or_cluster = (
        _as_bool(row.get("is_golden_pocket"))
        or _as_bool(row.get("is_cluster_active"))
        or _as_bool(row.get("Is_Golden_Pocket"))
        or _as_bool(row.get("Is_Golden_Pocket_Confluence"))
        or _as_bool(row.get("Fib_Golden_Pocket"))
        or _as_bool(row.get("Is_Cluster_Active"))
        or _as_bool(row.get("Cluster_Active"))
        or _norm_str(row.get("Cluster_Type"), "") not in ("", "NONE", "None")
        or ("GOLDEN" in _norm_str(row.get("Fib_Zone"), "").upper())
    )
    if is_gp_or_cluster:
        location_pts += 15

    # Money Zone (POC/VAH/VAL) or Weekly Pivot within +-0.5%
    near_mz_or_pivot = (
        _as_bool(row.get("vol_fib_confluence_flag"))
        or _as_bool(row.get("Vol_Fib_Confluence_Flag"))
        or _as_bool(row.get("pivot_confluence"))
        or _as_bool(row.get("Pivot_Confluence"))
        or _as_bool(row.get("Is_Golden_Pivot_Bullish"))
        or _as_bool(row.get("Is_Golden_Pivot_Bearish"))
        or _as_bool(row.get("Daily_Open_In_Weekly_MZ"))
        or _as_bool(row.get("Near_Weekly_R1"))
        or _as_bool(row.get("Near_Weekly_S1"))
        or _as_bool(row.get("Near_Daily_R1"))
        or _as_bool(row.get("Near_Daily_S1"))
    )
    if not near_mz_or_pivot:
        ltp = _as_float(row.get("LTP") or row.get("Close") or row.get("close"), 0.0)
        if ltp > 0:
            for lvl_key in (
                "Weekly_POC", "Weekly_VAH", "Weekly_VAL",
                "PD_VAH", "PD_VAL", "PD_POC",
                "Weekly_Pivot", "Weekly_PP", "W_PP",
            ):
                lvl = _as_float(row.get(lvl_key), 0.0)
                if lvl > 0 and abs(ltp - lvl) / lvl <= 0.005:
                    near_mz_or_pivot = True
                    break
    if near_mz_or_pivot:
        location_pts += 10

    # ---- 3. Volatility (20 pts max) ----
    volatility_pts = 0
    alert_trig = _norm_str(row.get("alert_trigger") or row.get("BB_KC_Alert_D")).upper()
    alert_trig_1h = _norm_str(row.get("BB_KC_Alert_1H")).upper()
    dot_col = _norm_str(row.get("dot_color") or row.get("BB_KC_Dot_D")).upper()
    mom_col = _norm_str(row.get("BB_KC_Mom_Color_D") or row.get("mom_color")).upper()

    is_fire = alert_trig in ("BULL_SQUEEZE_FIRE", "BEAR_SQUEEZE_FIRE") or alert_trig_1h in (
        "BULL_SQUEEZE_FIRE",
        "BEAR_SQUEEZE_FIRE",
    )
    if is_fire:
        # Confirm directional alignment if explicit momentum color is provided
        fire_ok = True
        if direction == "LONG" and alert_trig == "BEAR_SQUEEZE_FIRE" and alert_trig_1h != "BULL_SQUEEZE_FIRE":
            fire_ok = False
        elif direction == "SHORT" and alert_trig == "BULL_SQUEEZE_FIRE" and alert_trig_1h != "BEAR_SQUEEZE_FIRE":
            fire_ok = False
        if fire_ok:
            volatility_pts += 20
    elif dot_col == "BLACK":
        # Still coiling in squeeze
        if not mom_col or mom_col in ("NONE",) or (
            (direction == "LONG" and mom_col in ("BRIGHT_GREEN", "DARK_GREEN"))
            or (direction == "SHORT" and mom_col in ("BRIGHT_RED", "DARK_RED"))
            or direction == "NEUTRAL"
        ):
            volatility_pts += 10

    # ---- 4. Macro Flow (15 pts max) ----
    macro_pts = 0
    if "sector_aligned" in row and row.get("sector_aligned") is not None:
        if _as_bool(row.get("sector_aligned")):
            macro_pts += 15
    elif "Darvas_Sector_Aligned" in row and _as_bool(row.get("Darvas_Sector_Aligned")):
        macro_pts += 15
    elif "Stage3_Sector_Aligned" in row and _as_bool(row.get("Stage3_Sector_Aligned")):
        macro_pts += 15
    else:
        quad = _norm_str(row.get("Sector_Quadrant"), "").lower()
        breadth = _as_float(row.get("Sector_Breadth%"), -1.0)
        if quad:
            if direction == "LONG" and any(k in quad for k in ("improving", "leading")):
                if breadth < 0 or breadth >= 50.0:
                    macro_pts += 15
            elif direction == "SHORT" and any(k in quad for k in ("weakening", "lagging")):
                if breadth < 0 or breadth <= 50.0:
                    macro_pts += 15

    # ---- 5. Derivatives (10 pts max) ----
    deriv_pts = 0
    if "oi_buildup_aligned" in row and row.get("oi_buildup_aligned") is not None:
        if _as_bool(row.get("oi_buildup_aligned")):
            deriv_pts += 5
    else:
        oi_str = _norm_str(row.get("OI_Buildup"), "").upper()
        if direction == "LONG" and oi_str in ("LONG BUILDUP", "SHORT COVERING"):
            deriv_pts += 5
        elif direction == "SHORT" and oi_str in ("SHORT BUILDUP", "LONG UNWINDING"):
            deriv_pts += 5

    is_in_ban = _as_bool(row.get("is_in_ban") if "is_in_ban" in row else row.get("Is_In_Ban", False))
    sizing_status = _norm_str(row.get("sizing_status") or row.get("Sizing_Status"), "").upper()
    if not is_in_ban and sizing_status == "OK":
        deriv_pts += 5

    total_score = int(max(0, min(structure_pts + location_pts + volatility_pts + macro_pts + deriv_pts, 100)))

    # Highest precedence structural state for SQLite deduplication & upgrades
    if upgrade_sig not in ("NONE", ""):
        primary_state = upgrade_sig
    elif d_state in ("BREAKOUT", "BREAKDOWN", "BREAKOUT_LOW_VOL", "BREAKDOWN_LOW_VOL"):
        primary_state = "BREAKOUT" if "BREAKOUT" in d_state else "BREAKDOWN"
    elif d_state_1h in ("BREAKOUT", "BREAKDOWN"):
        primary_state = d_state_1h
    elif d_state in ("INSIDE_BOX", "FORMING"):
        primary_state = d_state
    else:
        primary_state = "NONE"

    breakdown = (
        f"Str:{structure_pts:+d} Loc:{location_pts} Vol:{volatility_pts} "
        f"Mac:{macro_pts} Drv:{deriv_pts}"
    )

    return {
        "Master_Confluence_Score": total_score,
        "Master_Direction": direction,
        "Master_Structural_State": primary_state,
        "Master_Score_Breakdown": breakdown,
    }


def compute_confluence_score(row: dict) -> int:
    """Spec-exact entry point returning integer 0-100 Master Confluence Score."""
    return int(evaluate_master_confluence_row(row)["Master_Confluence_Score"])


def enrich_master_confluence_df(
    df: pd.DataFrame,
    stage0_primary_regime: str = "Off",
    bypass_stage3_early_dist: bool = False,
) -> pd.DataFrame:
    """Enrich Screener V2 DataFrame with Master Confluence columns."""
    if df is None or df.empty:
        out = pd.DataFrame() if df is None else df.copy()
        for col, default in (
            ("Master_Confluence_Score", 0),
            ("Master_Direction", "NEUTRAL"),
            ("Master_Structural_State", "NONE"),
            ("Master_Score_Breakdown", ""),
        ):
            if col not in out.columns:
                out[col] = default
        return out

    import dual_30w_sma_gatekeeper_engine

    out = df.copy()
    records = out.to_dict("records")
    evaluated = [evaluate_master_confluence_row(rec) for rec in records]
    eval_df = pd.DataFrame(evaluated, index=out.index)
    for col in eval_df.columns:
        out[col] = eval_df[col]

    s0_bias = dual_30w_sma_gatekeeper_engine.get_regime_direction_bias(stage0_primary_regime)
    if s0_bias == "BULL":
        s3_ok = (out["Stage3_Active"] == True) if ("Stage3_Active" in out.columns and bypass_stage3_early_dist) else pd.Series(False, index=out.index)
        m_opp = (out["Master_Direction"] == "SHORT") & ~s3_ok
        if m_opp.any():
            out.loc[m_opp, "Master_Direction"] = "NEUTRAL"
            out.loc[m_opp, "Master_Confluence_Score"] = 0
    elif s0_bias == "BEAR":
        m_opp = out["Master_Direction"] == "LONG"
        if m_opp.any():
            out.loc[m_opp, "Master_Direction"] = "NEUTRAL"
            out.loc[m_opp, "Master_Confluence_Score"] = 0
    return out


def get_top5_master_leaderboard(
    df: pd.DataFrame,
    min_score: float = 65.0,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return top N setups sorted by Master_Confluence_Score DESC where score >= min_score."""
    if df is None or df.empty:
        return pd.DataFrame()
    work = df if "Master_Confluence_Score" in df.columns else enrich_master_confluence_df(df)
    qualified = work[pd.to_numeric(work["Master_Confluence_Score"], errors="coerce").fillna(0) >= float(min_score)].copy()
    if qualified.empty:
        return qualified
    sort_cols = ["Master_Confluence_Score"]
    asc = [False]
    if "Confluence_Score" in qualified.columns:
        sort_cols.append("Confluence_Score")
        asc.append(False)
    return qualified.sort_values(by=sort_cols, ascending=asc).head(int(top_n)).reset_index(drop=True)


def init_cooldown_db(db_path: str = DEFAULT_COOLDOWN_DB_PATH) -> None:
    """Ensure SQLite alert_cooldown table exists."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS alert_cooldown ("
            "symbol TEXT PRIMARY KEY, "
            "last_state TEXT, "
            "last_score REAL, "
            "last_alert_ts INTEGER"
            ")"
        )
        conn.commit()


def should_dispatch_alert(
    db_path: str,
    symbol: str,
    new_state: str,
    new_score: float,
    min_score: float = 65.0,
    cooldown_sec: int = 14400,
    now_ts: Optional[int] = None,
    record_if_dispatched: bool = True,
) -> bool:
    """Return True if alert passes score threshold and cooldown/state-upgrade rules.

    Allows immediate re-notification when a setup upgrades its structural rank in
    STATE_RANK (e.g., BREAKOUT (2) -> RETEST_HOLD_LONG (3)), otherwise enforces
    `cooldown_sec` seconds (14400 = 4h intraday, 86400 = 24h EOD).
    """
    if float(new_score) < float(min_score):
        return False

    sym_clean = str(symbol).strip().upper()
    new_state_clean = _norm_str(new_state, "NONE").upper()
    now = int(time.time()) if now_ts is None else int(now_ts)

    init_cooldown_db(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT last_state, last_score, last_alert_ts FROM alert_cooldown WHERE symbol = ?",
            (sym_clean,),
        )
        existing = cur.fetchone()

        if existing is not None:
            last_state, _last_score, last_ts = existing
            last_rank = STATE_RANK.get(str(last_state or "NONE").upper(), 0)
            new_rank = STATE_RANK.get(new_state_clean, 0)
            is_upgrade = new_rank > last_rank
            elapsed = now - int(last_ts or 0)
            if not is_upgrade and elapsed < int(cooldown_sec):
                return False

        if record_if_dispatched:
            conn.execute(
                "INSERT INTO alert_cooldown (symbol, last_state, last_score, last_alert_ts) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(symbol) DO UPDATE SET "
                "last_state=excluded.last_state, "
                "last_score=excluded.last_score, "
                "last_alert_ts=excluded.last_alert_ts",
                (sym_clean, new_state_clean, float(new_score), now),
            )
            conn.commit()
    return True
