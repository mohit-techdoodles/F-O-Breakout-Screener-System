"""
List of NSE F&O Permitted Stocks and Universe Manager
Synced with official NSE `fo_mktlots.csv` (Individual Equity F&O Securities).
"""

import re
import time
from typing import Dict, List, Optional

import requests

NSE_MKT_LOTS_URL = "https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv"
_LIVE_FO_CACHE: Dict[str, object] = {"symbols": None, "fetched_at": 0.0}

# Curated, verified active NSE F&O Individual Equity symbols (224 official NSE F&O stocks synced Dec 30, 2026)
VERIFIED_FO_STOCKS = [
    "360ONE", "ABB", "ABCAPITAL", "ACUTAAS", "ADANIENSOL", "ADANIENT", "ADANIGREEN",
    "ADANIPORTS", "ADANIPOWER", "ALKEM", "AMBER", "AMBUJACEM", "ANANDRATHI", "ANGELONE",
    "APARINDS", "APLAPOLLO", "APOLLOHOSP", "ASHOKLEY", "ASIANPAINT", "ASTRAL",
    "ATHERENERG", "AUBANK", "AUROPHARMA", "AXISBANK", "BAJAJ-AUTO", "BAJAJFINSV",
    "BAJFINANCE", "BANDHANBNK", "BANKBARODA", "BANKINDIA", "BDL", "BEL", "BHARATFORG",
    "BHARTIARTL", "BHEL", "BIOCON", "BLUESTARCO", "BOSCHLTD", "BPCL", "BRITANNIA",
    "BSE", "CAMS", "CANBK", "CDSL", "CGPOWER", "CHOLAFIN", "CIPLA", "COALINDIA",
    "COCHINSHIP", "COFORGE", "COLPAL", "CONCOR", "COROMANDEL", "CROMPTON", "CUB",
    "CUMMINSIND", "CUPID", "DABUR", "DATAPATTNS", "DELHIVERY", "DIVISLAB", "DIXON", "DLF",
    "DMART", "DRREDDY", "EICHERMOT", "ENRIN", "ETERNAL", "FEDERALBNK", "FORCEMOT",
    "FORTIS", "GAIL", "GLENMARK", "GMRAIRPORT", "GODFRYPHLP", "GODREJCP", "GODREJPROP",
    "GRASIM", "GROWW", "GVT&D", "HAL", "HAVELLS", "HBLENGINE", "HCLTECH", "HDFCAMC",
    "HDFCBANK", "HDFCLIFE", "HEROMOTOCO", "HINDALCO", "HINDPETRO", "HINDUNILVR",
    "HINDZINC", "HYUNDAI", "ICICIBANK", "ICICIGI", "ICICILIFE", "IDEA", "IDFCFIRSTB",
    "INDHOTEL", "INDIANB", "INDIGO", "INDUSINDBK", "INDUSTOWER", "INFY", "IOC", "IRFC",
    "ITC", "JINDALSTEL", "JIOFIN", "JSWENERGY", "JSWSTEEL", "JUBLFOOD", "KALYANKJIL",
    "KARURVYSYA", "KAYNES", "KEI", "KFINTECH", "KOTAKBANK", "KPITTECH", "LAURUSLABS",
    "LENSKART", "LICHSGFIN", "LICI", "LLOYDSME", "LODHA", "LT", "LTF", "LTM", "LUPIN",
    "M&M", "MAHABANK", "MANAPPURAM", "MANKIND", "MARICO", "MARUTI", "MAXHEALTH",
    "MAZDOCK", "MCX", "MFSL", "MOTHERSON", "MOTILALOFS", "MPHASIS", "MUTHOOTFIN",
    "NAM-INDIA", "NATIONALUM", "NAUKRI", "NAVINFLUOR", "NBCC", "NESTLEIND", "NHPC",
    "NMDC", "NTPC", "NYKAA", "OBEROIRLTY", "OFSS", "OIL", "ONGC", "PAGEIND",
    "PATANJALI", "PAYTM", "PERSISTENT", "PETRONET", "PFC", "PGEL", "PHOENIXLTD",
    "PIDILITIND", "PIIND", "PNB", "PNBHOUSING", "POLICYBZR", "POLYCAB", "POWERGRID",
    "POWERINDIA", "PREMIERENE", "PRESTIGE", "RADICO", "RBLBANK", "RECLTD", "RELIANCE",
    "RVNL", "SAGILITY", "SAIL", "SBICARD", "SBILIFE", "SBIN", "SHREECEM", "SHRIRAMFIN",
    "SIEMENS", "SOLARINDS", "SONACOMS", "SRF", "SUNPHARMA", "SUPREMEIND", "SUZLON",
    "SWIGGY", "SYRMA", "TATACONSUM", "TATAELXSI", "TATAPOWER", "TATASTEEL", "TCS",
    "TDPOWERSYS", "TECHM", "TIINDIA", "TITAN", "TMPV", "TORNTPHARM", "TRENT",
    "TVSMOTOR", "UJJIVANSFB", "ULTRACEMCO", "UNIONBANK", "UNITDSPR", "UNOMINDA", "UPL",
    "VBL", "VEDL", "VMM", "VOLTAS", "WAAREEENER", "WIPRO", "WOCKPHARMA", "YESBANK",
    "ZYDUSLIFE",
]

NIFTY_50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO",
    "BAJAJFINSV", "BAJFINANCE", "BHARTIARTL", "BPCL", "BRITANNIA", "CIPLA",
    "COALINDIA", "DIVISLAB", "DRREDDY", "EICHERMOT", "GRASIM", "HCLTECH",
    "HDFCBANK", "HDFCLIFE", "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK",
    "INDUSINDBK", "INFY", "ITC", "JSWSTEEL", "KOTAKBANK", "LT", "M&M",
    "MARUTI", "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE",
    "SBIN", "SUNPHARMA", "TATACONSUM", "TATASTEEL", "TCS",
    "TECHM", "TITAN", "ULTRACEMCO", "WIPRO",
]

BANK_NIFTY = [
    "AUBANK", "AXISBANK", "BANDHANBNK", "BANKBARODA", "FEDERALBNK", "HDFCBANK",
    "ICICIBANK", "IDFCFIRSTB", "INDUSINDBK", "KOTAKBANK", "PNB", "SBIN",
]

TOP_30_LIQUID = [
    "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL",
    "ITC", "LT", "BAJFINANCE", "KOTAKBANK", "AXISBANK", "MARUTI", "SUNPHARMA",
    "TITAN", "ULTRACEMCO", "NTPC", "POWERGRID", "M&M", "TATASTEEL", "JSWSTEEL",
    "ADANIENT", "ADANIPORTS", "COALINDIA", "BAJAJFINSV", "HINDALCO", "EICHERMOT",
    "DIVISLAB", "CIPLA", "TRENT",
]


def sanitize_symbol(symbol: str) -> bool:
    """Validates that a symbol contains only valid alphanumeric/ticker characters."""
    if not symbol or not isinstance(symbol, str):
        return False
    return bool(re.match(r"^[A-Z0-9&-]{2,15}$", symbol.strip().upper()))


def parse_nse_fo_equities_csv(csv_text: str) -> List[str]:
    """Extract only Individual Equity F&O symbols (excluding Index derivatives) from `fo_mktlots.csv`."""
    if not csv_text:
        return []
    syms: List[str] = []
    in_indiv = False
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("derivatives on individual securities"):
            in_indiv = True
            continue
        if not in_indiv:
            continue
        parts = [p.strip().upper() for p in line.split(",")]
        if len(parts) >= 2:
            sym = parts[1]
            if sym and sym != "SYMBOL" and sanitize_symbol(sym):
                syms.append(sym)
    return sorted(list(set(syms)))


def fetch_live_nse_fo_stocks(timeout: float = 5.0, ttl_sec: int = 43200) -> Optional[List[str]]:
    """Fetch and cache the live NSE F&O individual securities list from `nsearchives.nseindia.com`."""
    now = time.time()
    cached = _LIVE_FO_CACHE.get("symbols")
    fetched_at = float(_LIVE_FO_CACHE.get("fetched_at") or 0.0)
    if cached and (now - fetched_at) < ttl_sec:
        return list(cached)  # type: ignore[arg-type]

    try:
        resp = requests.get(
            NSE_MKT_LOTS_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            parsed = parse_nse_fo_equities_csv(resp.text)
            if len(parsed) >= 100:
                _LIVE_FO_CACHE["symbols"] = parsed
                _LIVE_FO_CACHE["fetched_at"] = now
                return list(parsed)
    except Exception:
        pass
    return None


def get_fo_universe(sync_live: bool = False) -> List[str]:
    """Returns the validated list of active NSE F&O individual equity symbols."""
    if sync_live:
        live = fetch_live_nse_fo_stocks()
        if live:
            return live
    return [s for s in sorted(list(set(VERIFIED_FO_STOCKS))) if sanitize_symbol(s)]


def get_yf_symbol(symbol: str) -> str:
    """Formats an NSE symbol for Yahoo Finance (e.g., RELIANCE -> RELIANCE.NS)"""
    clean_sym = symbol.strip().upper()
    return f"{clean_sym}.NS"
