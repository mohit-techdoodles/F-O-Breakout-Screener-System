"""
Module: trade_journal_engine.py
Section 2.3: One-Click Trade Journal Sync (SQLite `trade_journal.db` + Optional Google Sheets API).

Schema matches Developer Spec Page 6:
  trade_id, logged_at_ist, symbol, direction, setup_type, score,
  entry, sl, t1, t2, contract_series, ivp_tag, lots, status, realized_pnl_inr
"""

import datetime
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

DEFAULT_JOURNAL_DB_PATH = Path(__file__).resolve().parent / "trade_journal.db"

JOURNAL_COLUMNS: List[str] = [
    "trade_id",
    "logged_at_ist",
    "symbol",
    "direction",
    "setup_type",
    "score",
    "entry",
    "sl",
    "t1",
    "t2",
    "contract_series",
    "ivp_tag",
    "lots",
    "status",
    "realized_pnl_inr",
]

VALID_TRADE_STATUSES: tuple[str, ...] = ("OPEN", "T1_HIT", "SL_HIT", "CLOSED")


def init_journal_db(db_path: Optional[Path] = None) -> Path:
    """Creates `trade_journal` SQLite table if absent and returns the resolved path."""
    target = Path(db_path) if db_path is not None else DEFAULT_JOURNAL_DB_PATH
    with sqlite3.connect(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trade_journal (
                trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                logged_at_ist TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                setup_type TEXT,
                score REAL,
                entry REAL,
                sl REAL,
                t1 REAL,
                t2 REAL,
                contract_series TEXT,
                ivp_tag TEXT,
                lots INTEGER,
                status TEXT NOT NULL DEFAULT 'OPEN',
                realized_pnl_inr REAL NOT NULL DEFAULT 0.0
            )
            """
        )
        conn.commit()
    return target


def _get_google_sheet_client():
    """
    Returns `(worksheet, None)` if Google Sheets credentials + Sheet ID are configured
    and `gspread` is installed; otherwise `(None, reason_or_none)`.
    """
    sheet_id = os.environ.get("TRADE_JOURNAL_SHEET_ID", "").strip()
    creds_raw = os.environ.get("GCP_SERVICE_ACCOUNT_JSON", "").strip()

    if not sheet_id or not creds_raw:
        try:
            import streamlit as st
            if "TRADE_JOURNAL_SHEET_ID" in st.secrets:
                sheet_id = str(st.secrets["TRADE_JOURNAL_SHEET_ID"]).strip()
            if "gcp_service_account" in st.secrets:
                creds_raw = dict(st.secrets["gcp_service_account"])
        except Exception:
            pass

    if not sheet_id or not creds_raw:
        return None, None

    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError:
        return None, "Install `gspread` and `google-auth` to enable Google Sheets sync."

    try:
        info = json.loads(creds_raw) if isinstance(creds_raw, str) else creds_raw
        scopes = ["https://www.googleapis.com/auth/spreadsheets"]
        creds = Credentials.from_service_account_info(info, scopes=scopes)
        gc = gspread.authorize(creds)
        sh = gc.open_by_key(sheet_id)
        ws = sh.sheet1
        first_row = ws.row_values(1)
        if not first_row:
            ws.append_row(JOURNAL_COLUMNS)
        return ws, None
    except Exception as exc:
        return None, f"Google Sheets sync skipped ({exc})"


def log_trade_setup(
    trade_data: Dict[str, Any],
    db_path: Optional[Path] = None,
    sync_google_sheets: bool = True,
) -> Dict[str, Any]:
    """
    Logs a trade setup into SQLite `trade_journal.db` (and mirrors to Google Sheets if configured).
    Returns `{"trade_id": int, "logged_at_ist": str, "gsheet_synced": bool, "gsheet_note": str}`.
    """
    target = init_journal_db(db_path)
    logged_at = str(
        trade_data.get("logged_at_ist")
        or datetime.datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
    )

    record = (
        logged_at,
        str(trade_data.get("symbol", "")).upper(),
        str(trade_data.get("direction", "BULLISH")).upper(),
        str(trade_data.get("setup_type", "SCREENER_V2")),
        float(trade_data.get("score", 0.0)),
        float(trade_data.get("entry", 0.0)),
        float(trade_data.get("sl", 0.0)),
        float(trade_data.get("t1", 0.0)),
        float(trade_data.get("t2", 0.0)),
        str(trade_data.get("contract_series", "CURRENT_MONTH")),
        str(trade_data.get("ivp_tag", "NEUTRAL_STANDARD")),
        int(trade_data.get("lots", 1)),
        str(trade_data.get("status", "OPEN")).upper(),
        float(trade_data.get("realized_pnl_inr", 0.0)),
    )

    with sqlite3.connect(target) as conn:
        cur = conn.execute(
            """
            INSERT INTO trade_journal (
                logged_at_ist, symbol, direction, setup_type, score,
                entry, sl, t1, t2, contract_series, ivp_tag, lots,
                status, realized_pnl_inr
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            record,
        )
        trade_id = int(cur.lastrowid)
        conn.commit()

    gsheet_synced = False
    gsheet_note = "SQLite Local"
    if sync_google_sheets:
        ws, err_note = _get_google_sheet_client()
        if ws is not None:
            try:
                ws.append_row([trade_id, *record])
                gsheet_synced = True
                gsheet_note = "Synced to SQLite + Google Sheets"
            except Exception as exc:
                gsheet_note = f"SQLite OK (Sheets append error: {exc})"
        elif err_note:
            gsheet_note = err_note

    return {
        "trade_id": trade_id,
        "logged_at_ist": logged_at,
        "gsheet_synced": gsheet_synced,
        "gsheet_note": gsheet_note,
    }


def list_trade_journal(db_path: Optional[Path] = None) -> pd.DataFrame:
    """Returns all logged trade setups ordered newest-first."""
    target = init_journal_db(db_path)
    with sqlite3.connect(target) as conn:
        df = pd.read_sql_query(
            f"SELECT {', '.join(JOURNAL_COLUMNS)} FROM trade_journal ORDER BY trade_id DESC",
            conn,
        )
    if not df.empty:
        return df

    # Fallback read from Google Sheets if local SQLite container restarted empty
    ws, _ = _get_google_sheet_client()
    if ws is not None:
        try:
            records = ws.get_all_records()
            if records:
                return pd.DataFrame(records).sort_values(by="trade_id", ascending=False).reset_index(drop=True)
        except Exception:
            pass
    return pd.DataFrame(columns=JOURNAL_COLUMNS)


def update_trade_status(
    trade_id: int,
    new_status: str,
    realized_pnl_inr: float,
    db_path: Optional[Path] = None,
) -> bool:
    """Updates lifecycle status (`OPEN`, `T1_HIT`, `SL_HIT`, `CLOSED`) and realized P&L."""
    clean_status = str(new_status).strip().upper()
    if clean_status not in VALID_TRADE_STATUSES:
        raise ValueError(f"Invalid trade status: {clean_status}")

    target = init_journal_db(db_path)
    with sqlite3.connect(target) as conn:
        cur = conn.execute(
            "UPDATE trade_journal SET status = ?, realized_pnl_inr = ? WHERE trade_id = ?",
            (clean_status, float(realized_pnl_inr), int(trade_id)),
        )
        conn.commit()
        return cur.rowcount > 0


def compute_journal_expectancy_stats(df_journal: pd.DataFrame) -> Dict[str, Any]:
    """Computes live realized win rate and average P&L across closed/resolved trades."""
    if df_journal is None or df_journal.empty:
        return {
            "total_trades": 0,
            "open_trades": 0,
            "closed_trades": 0,
            "win_rate_pct": 0.0,
            "total_realized_pnl": 0.0,
            "avg_pnl_per_trade": 0.0,
        }

    total_n = len(df_journal)
    open_n = int((df_journal["status"] == "OPEN").sum())
    resolved = df_journal[df_journal["status"].isin(["T1_HIT", "SL_HIT", "CLOSED"])]
    closed_n = len(resolved)

    if closed_n == 0:
        return {
            "total_trades": total_n,
            "open_trades": open_n,
            "closed_trades": 0,
            "win_rate_pct": 0.0,
            "total_realized_pnl": 0.0,
            "avg_pnl_per_trade": 0.0,
        }

    pnls = pd.to_numeric(resolved["realized_pnl_inr"], errors="coerce").fillna(0.0)
    wins = int((pnls > 0).sum())
    return {
        "total_trades": total_n,
        "open_trades": open_n,
        "closed_trades": closed_n,
        "win_rate_pct": round((wins / closed_n) * 100.0, 1),
        "total_realized_pnl": round(float(pnls.sum()), 2),
        "avg_pnl_per_trade": round(float(pnls.mean()), 2),
    }
