"""
Module: spot_fut_email_alerts.py
Email Notification & Watchlist Engine for Selected F&O Stocks:
  - Option A Rule: Exact .70 / .75 paise decimal match across Spot & Future
    (Intraday High / Low AND Market Closing / Live Close).
  - Futures prices use the Cost-of-Carry model (Spot * (1 + r * DTE/365), 0.05 tick).
  - Persistent UI Watchlist & Recipient Config (`email_alert_config.json`, default krrunalraval@gmail.com).
  - Alert Only When Conditions Trigger (`only_when_triggered=True`).
  - Free Gmail App Password SMTP Delivery (`SMTP_EMAIL` + `SMTP_APP_PASSWORD`).
"""

import datetime
from email.message import EmailMessage
import html
import json
import os
from pathlib import Path
import smtplib
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from fo_stocks import TOP_30_LIQUID
from fno_derivatives_risk_layer import is_nse_trading_day
from screener_v2_engine import (
    ensure_decimal_columns,
    fetch_daily_1y_data_v2,
    fetch_intraday_data_v2,
    fetch_universe_data_v2,
)
from swing_optimization_filters import fetch_benchmark_daily_data

DEFAULT_RECIPIENT_EMAIL: str = "krrunalraval@gmail.com"
DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "email_alert_config.json"


def parse_recipient_emails(raw: Any) -> List[str]:
    """Parses comma/semicolon-separated email strings or lists into clean unique addresses."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        tokens = [str(x).strip() for x in raw]
    else:
        tokens = str(raw).replace(";", ",").replace("\n", ",").split(",")
    cleaned: List[str] = []
    seen = set()
    for t in tokens:
        addr = t.strip()
        if addr and "@" in addr and addr.lower() not in seen:
            seen.add(addr.lower())
            cleaned.append(addr)
    return cleaned


def load_email_alert_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads saved alert watchlist and recipient config with safe defaults."""
    target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    defaults: Dict[str, Any] = {
        "recipient_emails": [DEFAULT_RECIPIENT_EMAIL],
        "watchlist_symbols": list(TOP_30_LIQUID),
        "rule_mode": "EXACT_70_75",
        "only_when_triggered": True,
        "updated_at_ist": "",
    }
    if not target.exists():
        return defaults
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return defaults
        emails = parse_recipient_emails(data.get("recipient_emails")) or [DEFAULT_RECIPIENT_EMAIL]
        raw_syms = data.get("watchlist_symbols", TOP_30_LIQUID)
        syms = [str(s).strip().upper() for s in raw_syms if str(s).strip()]
        return {
            "recipient_emails": emails,
            "watchlist_symbols": syms if syms else list(TOP_30_LIQUID),
            "rule_mode": "EXACT_70_75",
            "only_when_triggered": bool(data.get("only_when_triggered", True)),
            "updated_at_ist": str(data.get("updated_at_ist", "")),
        }
    except Exception:
        return defaults


def save_email_alert_config(
    watchlist_symbols: Iterable[str],
    recipient_emails: Any,
    only_when_triggered: bool = True,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Persists selected stocks and recipient email(s) to JSON cleanly."""
    target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    clean_syms: List[str] = []
    seen_s = set()
    for s in watchlist_symbols:
        sym = str(s).strip().upper()
        if sym and sym not in seen_s:
            seen_s.add(sym)
            clean_syms.append(sym)

    emails = parse_recipient_emails(recipient_emails) or [DEFAULT_RECIPIENT_EMAIL]
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d %H:%M:%S IST")

    payload = {
        "recipient_emails": emails,
        "watchlist_symbols": clean_syms,
        "rule_mode": "EXACT_70_75",
        "only_when_triggered": bool(only_when_triggered),
        "updated_at_ist": now_ist,
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _paise(val: Any) -> int:
    try:
        f = float(val)
        if pd.isna(f) or f <= 0:
            return -1
        return int(round(f * 100.0)) % 100
    except Exception:
        return -1


def extract_exact_70_75_matches(
    df_universe: pd.DataFrame,
    watchlist_symbols: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Filters `df_universe` to `watchlist_symbols` (if supplied) and keeps ONLY rows where
    at least one of the 6 Spot/Future prices (Spot Close, Spot High, Spot Low,
    Fut Close, Fut High, Fut Low) ends in exact .70 or .75 paise.
    """
    if df_universe is None or df_universe.empty:
        return pd.DataFrame()

    df = ensure_decimal_columns(df_universe.copy())
    if watchlist_symbols is not None:
        watch_set = {str(s).strip().upper() for s in watchlist_symbols if str(s).strip()}
        if not watch_set:
            return pd.DataFrame()
        df = df[df["Symbol"].astype(str).str.strip().str.upper().isin(watch_set)].copy()

    if df.empty:
        return pd.DataFrame()

    matched_rows: List[Dict[str, Any]] = []
    price_specs = [
        ("Spot_Close", "Spot Close", "Closing"),
        ("Spot_High", "Spot High", "Intraday"),
        ("Spot_Low", "Spot Low", "Intraday"),
        ("Fut_Close", "Fut Close", "Closing"),
        ("Fut_High", "Fut High", "Intraday"),
        ("Fut_Low", "Fut Low", "Intraday"),
    ]

    for _, row in df.iterrows():
        hits: List[str] = []
        hit_sessions = set()
        for col, lbl, sess in price_specs:
            p = _paise(row.get(col))
            if p in (70, 75):
                hits.append(f"{lbl} (.{p:02d})")
                hit_sessions.add(sess)

        if not hits:
            continue

        if "Closing" in hit_sessions and "Intraday" in hit_sessions:
            sess_str = "Intraday & Closing"
        elif "Closing" in hit_sessions:
            sess_str = "Closing"
        else:
            sess_str = "Intraday (High/Low)"

        matched_rows.append({
            "Symbol": str(row.get("Symbol", "")),
            "Spot_Close": round(float(row.get("Spot_Close", row.get("LTP", 0.0))), 2),
            "Spot_High": round(float(row.get("Spot_High", row.get("Day_High", 0.0))), 2),
            "Spot_Low": round(float(row.get("Spot_Low", row.get("Day_Low", 0.0))), 2),
            "Fut_Close": round(float(row.get("Fut_Close", row.get("LTP", 0.0))), 2),
            "Fut_High": round(float(row.get("Fut_High", row.get("Day_High", 0.0))), 2),
            "Fut_Low": round(float(row.get("Fut_Low", row.get("Day_Low", 0.0))), 2),
            "Spot_Decimal": str(row.get("Spot_Decimal", "")),
            "Fut_Decimal": str(row.get("Fut_Decimal", "")),
            "Matched_Fields": ", ".join(hits),
            "Match_Session": sess_str,
            "One_Hour_Break_Status": str(row.get("One_Hour_Break_Status", "N/A")),
            "Chg%": round(float(row.get("Chg%", 0.0)), 2) if pd.notna(row.get("Chg%")) else 0.0,
            "Days_To_Expiry": int(row.get("Days_To_Expiry", 0)) if pd.notna(row.get("Days_To_Expiry")) else 0,
        })

    if not matched_rows:
        return pd.DataFrame()

    return pd.DataFrame(matched_rows).sort_values(by="Symbol").reset_index(drop=True)


def build_spot_fut_70_75_email_html(
    matches_df: pd.DataFrame,
    session_label: str,
    evaluated_count: int,
    scan_time_ist: str,
) -> str:
    """Renders a clean HTML email summarizing all exact .70 / .75 Spot & Future matches."""
    rows_html: List[str] = []
    for _, r in matches_df.iterrows():
        chg = float(r.get("Chg%", 0.0))
        chg_color = "#16a34a" if chg >= 0 else "#dc2626"
        rows_html.append(
            "<tr>"
            f"<td style='padding:8px;border:1px solid #d1d5db;font-weight:700;'>{html.escape(str(r['Symbol']))}</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;color:{chg_color};font-weight:600;'>{chg:+.2f}%</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;background:#fef3c7;font-weight:600;'>{html.escape(str(r['Matched_Fields']))}</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;'>{html.escape(str(r['Match_Session']))}</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;'>₹{r['Spot_Close']:.2f}</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;'>₹{r['Spot_High']:.2f} / ₹{r['Spot_Low']:.2f}</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;'>₹{r['Fut_Close']:.2f}</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;'>₹{r['Fut_High']:.2f} / ₹{r['Fut_Low']:.2f}</td>"
            f"<td style='padding:8px;border:1px solid #d1d5db;'>{html.escape(str(r['One_Hour_Break_Status']))}</td>"
            "</tr>"
        )

    return f"""
    <html>
      <body style="font-family:Arial,Helvetica,sans-serif;color:#111827;line-height:1.45;">
        <h2 style="margin-bottom:4px;color:#1d4ed8;">🎯 F&amp;O Spot &amp; Future .70 / .75 Decimal Alert ({html.escape(session_label)})</h2>
        <p style="margin-top:0;color:#4b5563;font-size:13px;">
          <b>Scan Time:</b> {html.escape(scan_time_ist)} &nbsp;|&nbsp;
          <b>Matched:</b> {len(matches_df)} of {evaluated_count} selected stocks &nbsp;|&nbsp;
          <b>Rule:</b> Exact .70 / .75 Paise (Spot &amp; Cost-of-Carry Future High / Low / Close)
        </p>
        <table style="border-collapse:collapse;width:100%;font-size:13px;">
          <thead>
            <tr style="background:#111827;color:#ffffff;text-align:left;">
              <th style="padding:8px;border:1px solid #374151;">Symbol</th>
              <th style="padding:8px;border:1px solid #374151;">Chg%</th>
              <th style="padding:8px;border:1px solid #374151;">Exact .70 / .75 Hits</th>
              <th style="padding:8px;border:1px solid #374151;">Scope</th>
              <th style="padding:8px;border:1px solid #374151;">Spot Close</th>
              <th style="padding:8px;border:1px solid #374151;">Spot High / Low</th>
              <th style="padding:8px;border:1px solid #374151;">Fut Close</th>
              <th style="padding:8px;border:1px solid #374151;">Fut High / Low</th>
              <th style="padding:8px;border:1px solid #374151;">1H Breakout Status</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
        <p style="font-size:11px;color:#6b7280;margin-top:12px;">
          Note: Future High/Low/Close values are modeled using NSE Cost-of-Carry (Spot &times; (1 + 6.5% &times; DTE/365), rounded to ₹0.05 tick).
        </p>
      </body>
    </html>
    """


def _resolve_smtp_credentials(
    smtp_email: Optional[str] = None,
    smtp_app_password: Optional[str] = None,
) -> tuple[str, str]:
    email_val = (smtp_email or os.environ.get("SMTP_EMAIL", "")).strip()
    pass_val = (smtp_app_password or os.environ.get("SMTP_APP_PASSWORD", "")).strip()
    if not email_val or not pass_val:
        try:
            import streamlit as st
            if not email_val:
                email_val = str(st.secrets.get("SMTP_EMAIL", "")).strip()
            if not pass_val:
                pass_val = str(st.secrets.get("SMTP_APP_PASSWORD", "")).strip()
        except Exception:
            pass
    return email_val, pass_val


def send_gmail_smtp_alert(
    recipients: Iterable[str],
    subject: str,
    html_body: str,
    text_body: str = "",
    smtp_email: Optional[str] = None,
    smtp_app_password: Optional[str] = None,
) -> bool:
    """Sends HTML + plain-text email over Gmail SSL SMTP (port 465)."""
    to_addrs = parse_recipient_emails(list(recipients) if not isinstance(recipients, str) else recipients)
    if not to_addrs:
        raise ValueError("At least one valid recipient email address is required.")

    sender_email, app_password = _resolve_smtp_credentials(smtp_email, smtp_app_password)
    if not sender_email or not app_password:
        raise EnvironmentError(
            "SMTP_EMAIL and SMTP_APP_PASSWORD must be configured (GitHub Secrets, Streamlit Secrets, or environment)."
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = ", ".join(to_addrs)
    msg.set_content(text_body or "Spot & Future .70/.75 Alert — please view in an HTML-capable email client.")
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
        server.login(sender_email, app_password)
        server.send_message(msg)
    return True


def run_spot_fut_70_75_email_scan(
    watchlist_symbols: Optional[Iterable[str]] = None,
    recipients: Optional[Any] = None,
    session_label: str = "Intraday Check",
    precomputed_df: Optional[pd.DataFrame] = None,
    only_when_triggered: bool = True,
    send_email: bool = True,
    skip_holiday_check: bool = False,
    smtp_email: Optional[str] = None,
    smtp_app_password: Optional[str] = None,
    config_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Scans client's selected stocks for exact .70 / .75 Spot & Future matches
    and sends Gmail SMTP notification ONLY when >= 1 stock matches (`only_when_triggered=True`).
    """
    now_ist = datetime.datetime.now(ZoneInfo("Asia/Kolkata"))
    if not skip_holiday_check and not is_nse_trading_day(now_ist.date()):
        return {
            "status": "skipped_holiday",
            "date": str(now_ist.date()),
            "matched_count": 0,
            "dispatched": False,
            "matches_df": pd.DataFrame(),
        }

    cfg = load_email_alert_config(config_path=config_path)
    syms = (
        [str(s).strip().upper() for s in watchlist_symbols if str(s).strip()]
        if watchlist_symbols is not None
        else cfg["watchlist_symbols"]
    )
    to_list = parse_recipient_emails(recipients) if recipients is not None else cfg["recipient_emails"]
    if not to_list:
        to_list = [DEFAULT_RECIPIENT_EMAIL]

    if precomputed_df is not None and not precomputed_df.empty:
        raw_df = precomputed_df.copy()
        # Fetch any watchlist symbol not present in the current Screener V2 selection
        existing_syms = set(raw_df["Symbol"].astype(str).str.strip().str.upper().tolist())
        missing_syms = [s for s in syms if s not in existing_syms]
        if missing_syms:
            d_1y = fetch_daily_1y_data_v2(missing_syms)
            d_intra = fetch_intraday_data_v2(missing_syms, timeframe="15m")
            d_bench = fetch_benchmark_daily_data("NIFTY_TOTAL_MARKET")
            extra_df, _ = fetch_universe_data_v2(
                missing_syms, timeframe="15m", df_1y=d_1y, df_intraday=d_intra, df_benchmark=d_bench
            )
            if not extra_df.empty:
                raw_df = pd.concat([raw_df, extra_df], ignore_index=True)
    else:
        d_1y = fetch_daily_1y_data_v2(syms)
        d_intra = fetch_intraday_data_v2(syms, timeframe="15m")
        d_bench = fetch_benchmark_daily_data("NIFTY_TOTAL_MARKET")
        raw_df, _ = fetch_universe_data_v2(
            syms, timeframe="15m", df_1y=d_1y, df_intraday=d_intra, df_benchmark=d_bench
        )

    matches_df = extract_exact_70_75_matches(raw_df, watchlist_symbols=syms)
    if matches_df.empty and only_when_triggered:
        return {
            "status": "no_matches_skipped",
            "date": str(now_ist.date()),
            "evaluated_count": len(syms),
            "matched_count": 0,
            "recipients": to_list,
            "dispatched": False,
            "matches_df": matches_df,
        }

    scan_time_str = now_ist.strftime("%d %b %Y, %I:%M %p IST")
    subject = (
        f"[NSE F&O .70/.75 Alert] {len(matches_df)} Match(es) — "
        f"{session_label} ({now_ist.strftime('%d %b %Y')})"
    )
    html_body = build_spot_fut_70_75_email_html(
        matches_df=matches_df,
        session_label=session_label,
        evaluated_count=len(syms),
        scan_time_ist=scan_time_str,
    )
    text_lines = [
        f"NSE F&O .70/.75 Alert ({session_label}) - {scan_time_str}",
        f"Matched {len(matches_df)} of {len(syms)} selected stocks:",
    ]
    for _, r in matches_df.iterrows():
        text_lines.append(
            f"- {r['Symbol']} ({r['Chg%']:+.2f}%): {r['Matched_Fields']} | "
            f"Spot C={r['Spot_Close']} (H={r['Spot_High']}/L={r['Spot_Low']}) | "
            f"Fut C={r['Fut_Close']} (H={r['Fut_High']}/L={r['Fut_Low']})"
        )

    dispatched = False
    if send_email and (not matches_df.empty or not only_when_triggered):
        dispatched = send_gmail_smtp_alert(
            recipients=to_list,
            subject=subject,
            html_body=html_body,
            text_body="\n".join(text_lines),
            smtp_email=smtp_email,
            smtp_app_password=smtp_app_password,
        )

    return {
        "status": "ok",
        "date": str(now_ist.date()),
        "evaluated_count": len(syms),
        "matched_count": len(matches_df),
        "recipients": to_list,
        "subject": subject,
        "dispatched": dispatched,
        "matches_df": matches_df,
    }
