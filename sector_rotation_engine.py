"""
Module: sector_rotation_engine.py
Technical Specification: Sector Rotation Engine for Swing Trading

Implements:
1. 4-Quadrant Sector Rotation Model (RRG-Style RS-Ratio & RS-Momentum centered at 100):
   - Raw RS = (Sector_Close / Benchmark_Close) * 100
   - RS-Ratio (Relative Trend): Rolling Z-score over `window` (default 14) days,
     scaled by 10, centered at 100, and smoothed by `smooth` (default 5) days.
   - RS-Momentum (Relative Velocity): Rate of change of RS-Ratio over `smooth` days,
     Z-score normalized over `window` days, scaled by 10, centered at 100, smoothed by `smooth` days.
   - Quadrants:
     * Improving: RS_Ratio < 100 & RS_Momentum >= 100 (Early Accumulation)
     * Leading:   RS_Ratio >= 100 & RS_Momentum >= 100 (Markup / Expansion)
     * Weakening: RS_Ratio >= 100 & RS_Momentum < 100  (Early Distribution)
     * Lagging:   RS_Ratio < 100 & RS_Momentum < 100   (Markdown / Breakdown)
2. Actionable Confirmation Filters:
   - Rotation Velocity (Rank_Delta): Prior_Rank (10d ago) - Current_Rank by RS_Momentum.
     * Bullish Trigger: Rank_Delta >= +3 while in Improving / Leading
     * Bearish Trigger: Rank_Delta <= -3 while in Weakening / Lagging
   - Internal Sector Breadth (Anti-Heavyweight Filter):
     * Breadth_% = (Count(Close > EMA_20) / Total_Sector_Constituents) * 100
     * Bullish Confirmation: Breadth_% > 60%
     * Bearish Confirmation: Breadth_% < 40%
3. Custom Equal-Weight Media Proxy (`NIFTY_MEDIA`):
   - Yahoo Finance `^CNXMEDIA` lacks continuous historical bars; computes an equal-weight
     normalized index series from active Media F&O constituents (SUNTV, PVRINOX).
4. Daily Parquet Caching & Top-Down Screener V2 Gatekeeper.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

from fo_stocks import VERIFIED_FO_STOCKS, get_yf_symbol


# =====================================================================
# 1. CONFIGURATION & NSE SECTORAL INDEX MAPPING
# =====================================================================

@dataclass(frozen=True)
class RotationConfig:
    window: int = 14
    smooth: int = 5
    rank_lookback: int = 10
    breadth_ema_period: int = 20
    bullish_breadth_min: float = 60.0
    bearish_breadth_max: float = 40.0
    benchmark_ticker: str = "^CRSLDX"   # "^CRSLDX" (Nifty 500/750 proxy) or "^NSEI" (Nifty 50)


# Central NSE Sectoral Index configuration (11 Spec Sectors + 3 F&O Universe Sectors)
SECTOR_INDEX_CONFIG: Dict[str, Dict[str, Any]] = {
    "NIFTY_BANK": {
        "name": "Nifty Bank",
        "feed_symbol": "^NSEBANK",
        "spec_core": True,
        "role": "High-beta financial rotation anchor",
    },
    "NIFTY_PSUBANK": {
        "name": "Nifty PSU Bank",
        "feed_symbol": "^CNXPSUBANK",
        "spec_core": True,
        "role": "High-beta state banking swings",
    },
    "NIFTY_IT": {
        "name": "Nifty IT",
        "feed_symbol": "^CNXIT",
        "spec_core": True,
        "role": "Export / USD-sensitive tech rotation",
    },
    "NIFTY_PHARMA": {
        "name": "Nifty Pharma",
        "feed_symbol": "^CNXPHARMA",
        "spec_core": True,
        "role": "Defensive / counter-cyclical swings",
    },
    "NIFTY_AUTO": {
        "name": "Nifty Auto",
        "feed_symbol": "^CNXAUTO",
        "spec_core": True,
        "role": "Domestic cyclical leadership",
    },
    "NIFTY_METAL": {
        "name": "Nifty Metal",
        "feed_symbol": "^CNXMETAL",
        "spec_core": True,
        "role": "Commodity-linked high-beta swings",
    },
    "NIFTY_REALTY": {
        "name": "Nifty Realty",
        "feed_symbol": "^CNXREALTY",
        "spec_core": True,
        "role": "Rate-sensitive momentum swings",
    },
    "NIFTY_ENERGY": {
        "name": "Nifty Energy",
        "feed_symbol": "^CNXENERGY",
        "spec_core": True,
        "role": "Oil, gas & power rotation",
    },
    "NIFTY_FMCG": {
        "name": "Nifty FMCG",
        "feed_symbol": "^CNXFMCG",
        "spec_core": True,
        "role": "Defensive rotation benchmark",
    },
    "NIFTY_INFRA": {
        "name": "Nifty Infra",
        "feed_symbol": "^CNXINFRA",
        "spec_core": True,
        "role": "Capex & industrial trend tracking",
    },
    "NIFTY_MEDIA": {
        "name": "Nifty Media (F&O Proxy)",
        "feed_symbol": "CUSTOM_EW_MEDIA",  # Equal-weight F&O constituent proxy (SUNTV, PVRINOX)
        "spec_core": True,
        "role": "Tactical high-beta rotation (Equal-Weight Media F&O Proxy)",
        "proxy_constituents": ("SUNTV", "PVRINOX"),
    },
    "NIFTY_FIN_SERVICE": {
        "name": "Nifty Financial Services",
        "feed_symbol": "NIFTY_FIN_SERVICE.NS",
        "spec_core": False,
        "role": "NBFC, Insurance & Capital Market financials",
    },
    "NIFTY_CONSUMPTION": {
        "name": "Nifty Consumption",
        "feed_symbol": "^CNXCONSUM",
        "spec_core": False,
        "role": "Retail, consumer durables & discretionary",
    },
    "NIFTY_MNC": {
        "name": "Nifty MNC & Chemicals",
        "feed_symbol": "^CNXMNC",
        "spec_core": False,
        "role": "Specialty chemicals, agrochem & MNC industrials",
    },
}

MEDIA_PROXY_CONSTITUENTS: Tuple[str, ...] = ("SUNTV", "PVRINOX")

# Complete Stock-to-Sector Mapping covering 100% of VERIFIED_FO_STOCKS
STOCK_SECTOR_MAP: Dict[str, str] = {
    # NIFTY IT
    "INFY": "NIFTY_IT", "TCS": "NIFTY_IT", "HCLTECH": "NIFTY_IT", "WIPRO": "NIFTY_IT",
    "TECHM": "NIFTY_IT", "COFORGE": "NIFTY_IT", "PERSISTENT": "NIFTY_IT", "BSOFT": "NIFTY_IT",
    "MPHASIS": "NIFTY_IT", "OFSS": "NIFTY_IT", "NAUKRI": "NIFTY_IT", "INDIAMART": "NIFTY_IT",
    "TATACOMM": "NIFTY_IT",
    # NIFTY BANK
    "HDFCBANK": "NIFTY_BANK", "ICICIBANK": "NIFTY_BANK", "KOTAKBANK": "NIFTY_BANK",
    "AXISBANK": "NIFTY_BANK", "INDUSINDBK": "NIFTY_BANK", "AUBANK": "NIFTY_BANK",
    "BANDHANBNK": "NIFTY_BANK", "FEDERALBNK": "NIFTY_BANK", "IDFCFIRSTB": "NIFTY_BANK",
    "RBLBANK": "NIFTY_BANK", "CUB": "NIFTY_BANK",
    # NIFTY PSU BANK
    "SBIN": "NIFTY_PSUBANK", "BANKBARODA": "NIFTY_PSUBANK", "PNB": "NIFTY_PSUBANK",
    "CANBK": "NIFTY_PSUBANK",
    # NIFTY FINANCIAL SERVICES
    "BAJFINANCE": "NIFTY_FIN_SERVICE", "BAJAJFINSV": "NIFTY_FIN_SERVICE", "CHOLAFIN": "NIFTY_FIN_SERVICE",
    "MUTHOOTFIN": "NIFTY_FIN_SERVICE", "SHRIRAMFIN": "NIFTY_FIN_SERVICE", "PFC": "NIFTY_FIN_SERVICE",
    "RECLTD": "NIFTY_FIN_SERVICE", "SBICARD": "NIFTY_FIN_SERVICE", "SBILIFE": "NIFTY_FIN_SERVICE",
    "HDFCLIFE": "NIFTY_FIN_SERVICE", "HDFCAMC": "NIFTY_FIN_SERVICE", "ICICIGI": "NIFTY_FIN_SERVICE",
    "LICI": "NIFTY_FIN_SERVICE", "LICHSGFIN": "NIFTY_FIN_SERVICE", "M&MFIN": "NIFTY_FIN_SERVICE",
    "MANAPPURAM": "NIFTY_FIN_SERVICE", "ABCAPITAL": "NIFTY_FIN_SERVICE", "CANFINHOME": "NIFTY_FIN_SERVICE",
    "LTF": "NIFTY_FIN_SERVICE", "MFSL": "NIFTY_FIN_SERVICE", "MCX": "NIFTY_FIN_SERVICE",
    "IEX": "NIFTY_FIN_SERVICE",
    # NIFTY AUTO
    "MARUTI": "NIFTY_AUTO", "M&M": "NIFTY_AUTO", "BAJAJ-AUTO": "NIFTY_AUTO",
    "EICHERMOT": "NIFTY_AUTO", "TVSMOTOR": "NIFTY_AUTO",
    "HEROMOTOCO": "NIFTY_AUTO", "ASHOKLEY": "NIFTY_AUTO", "BHARATFORG": "NIFTY_AUTO",
    "BALKRISIND": "NIFTY_AUTO", "APOLLOTYRE": "NIFTY_AUTO", "MRF": "NIFTY_AUTO",
    "BOSCHLTD": "NIFTY_AUTO", "MOTHERSON": "NIFTY_AUTO", "ESCORTS": "NIFTY_AUTO",
    "EXIDEIND": "NIFTY_AUTO",
    # NIFTY METAL
    "TATASTEEL": "NIFTY_METAL", "JSWSTEEL": "NIFTY_METAL", "HINDALCO": "NIFTY_METAL",
    "JINDALSTEL": "NIFTY_METAL", "VEDL": "NIFTY_METAL", "SAIL": "NIFTY_METAL",
    "NMDC": "NIFTY_METAL", "NATIONALUM": "NIFTY_METAL", "HINDCOPPER": "NIFTY_METAL",
    # NIFTY PHARMA & HEALTHCARE
    "SUNPHARMA": "NIFTY_PHARMA", "CIPLA": "NIFTY_PHARMA", "DRREDDY": "NIFTY_PHARMA",
    "DIVISLAB": "NIFTY_PHARMA", "LUPIN": "NIFTY_PHARMA", "AUROPHARMA": "NIFTY_PHARMA",
    "ALKEM": "NIFTY_PHARMA", "BIOCON": "NIFTY_PHARMA", "GRANULES": "NIFTY_PHARMA",
    "GLENMARK": "NIFTY_PHARMA", "IPCALAB": "NIFTY_PHARMA", "LAURUSLABS": "NIFTY_PHARMA",
    "TORNTPHARM": "NIFTY_PHARMA", "ZYDUSLIFE": "NIFTY_PHARMA", "ABBOTINDIA": "NIFTY_PHARMA",
    "SYNGENE": "NIFTY_PHARMA", "LALPATHLAB": "NIFTY_PHARMA", "METROPOLIS": "NIFTY_PHARMA",
    "MAXHEALTH": "NIFTY_PHARMA", "APOLLOHOSP": "NIFTY_PHARMA",
    # NIFTY FMCG
    "ITC": "NIFTY_FMCG", "HINDUNILVR": "NIFTY_FMCG", "NESTLEIND": "NIFTY_FMCG",
    "BRITANNIA": "NIFTY_FMCG", "TATACONSUM": "NIFTY_FMCG", "DABUR": "NIFTY_FMCG",
    "COLPAL": "NIFTY_FMCG", "GODREJCP": "NIFTY_FMCG", "MARICO": "NIFTY_FMCG",
    "VBL": "NIFTY_FMCG", "UBL": "NIFTY_FMCG", "UNITDSPR": "NIFTY_FMCG",
    "BALRAMCHIN": "NIFTY_FMCG",
    # NIFTY ENERGY
    "RELIANCE": "NIFTY_ENERGY", "ONGC": "NIFTY_ENERGY", "NTPC": "NIFTY_ENERGY",
    "POWERGRID": "NIFTY_ENERGY", "COALINDIA": "NIFTY_ENERGY", "BPCL": "NIFTY_ENERGY",
    "IOC": "NIFTY_ENERGY", "HINDPETRO": "NIFTY_ENERGY", "GAIL": "NIFTY_ENERGY",
    "TATAPOWER": "NIFTY_ENERGY", "IGL": "NIFTY_ENERGY", "MGL": "NIFTY_ENERGY",
    "PETRONET": "NIFTY_ENERGY",
    # NIFTY REALTY
    "DLF": "NIFTY_REALTY", "GODREJPROP": "NIFTY_REALTY", "OBEROIRLTY": "NIFTY_REALTY",
    # NIFTY INFRA & INDUSTRIAL
    "LT": "NIFTY_INFRA", "ULTRACEMCO": "NIFTY_INFRA", "AMBUJACEM": "NIFTY_INFRA",
    "ACC": "NIFTY_INFRA", "GRASIM": "NIFTY_INFRA", "DALBHARAT": "NIFTY_INFRA",
    "SHREECEM": "NIFTY_INFRA", "JKCEMENT": "NIFTY_INFRA", "RAMCOCEM": "NIFTY_INFRA",
    "INDIACEM": "NIFTY_INFRA", "ADANIPORTS": "NIFTY_INFRA", "GMRAIRPORT": "NIFTY_INFRA",
    "CONCOR": "NIFTY_INFRA", "BHEL": "NIFTY_INFRA", "SIEMENS": "NIFTY_INFRA",
    "ABB": "NIFTY_INFRA", "CUMMINSIND": "NIFTY_INFRA", "DELHIVERY": "NIFTY_INFRA",
    "INDUSTOWER": "NIFTY_INFRA", "HAL": "NIFTY_INFRA", "BEL": "NIFTY_INFRA",
    "ADANIENT": "NIFTY_INFRA", "BHARTIARTL": "NIFTY_INFRA", "IDEA": "NIFTY_INFRA",
    "INDIGO": "NIFTY_INFRA",
    # NIFTY MEDIA (Custom Equal-Weight F&O Proxy)
    "SUNTV": "NIFTY_MEDIA", "PVRINOX": "NIFTY_MEDIA",
    # NIFTY CONSUMPTION
    "TITAN": "NIFTY_CONSUMPTION", "TRENT": "NIFTY_CONSUMPTION", "ASIANPAINT": "NIFTY_CONSUMPTION",
    "BERGEPAINT": "NIFTY_CONSUMPTION", "HAVELLS": "NIFTY_CONSUMPTION", "POLYCAB": "NIFTY_CONSUMPTION",
    "VOLTAS": "NIFTY_CONSUMPTION", "CROMPTON": "NIFTY_CONSUMPTION", "DIXON": "NIFTY_CONSUMPTION",
    "JUBLFOOD": "NIFTY_CONSUMPTION", "BATAINDIA": "NIFTY_CONSUMPTION",
    "ABFRL": "NIFTY_CONSUMPTION", "PAGEIND": "NIFTY_CONSUMPTION", "KALYANKJIL": "NIFTY_CONSUMPTION",
    "INDHOTEL": "NIFTY_CONSUMPTION", "IRCTC": "NIFTY_CONSUMPTION",
    # NIFTY MNC & CHEMICALS
    "AARTIIND": "NIFTY_MNC", "ATUL": "NIFTY_MNC", "DEEPAKNTR": "NIFTY_MNC",
    "NAVINFLUOR": "NIFTY_MNC", "PIIND": "NIFTY_MNC", "SRF": "NIFTY_MNC",
    "TATACHEM": "NIFTY_MNC", "UPL": "NIFTY_MNC", "COROMANDEL": "NIFTY_MNC",
    "CHAMBLFERT": "NIFTY_MNC", "GNFC": "NIFTY_MNC", "ASTRAL": "NIFTY_MNC",
    "PIDILITIND": "NIFTY_MNC", "SOLARINDS": "NIFTY_MNC",
    # Active NSE F&O & Liquid Additions
    "ANGELONE": "NIFTY_FIN_SERVICE", "BSE": "NIFTY_FIN_SERVICE", "CAMS": "NIFTY_FIN_SERVICE",
    "CDSL": "NIFTY_FIN_SERVICE", "HUDCO": "NIFTY_FIN_SERVICE", "IRFC": "NIFTY_FIN_SERVICE",
    "JIOFIN": "NIFTY_FIN_SERVICE", "KFINTECH": "NIFTY_FIN_SERVICE", "PAYTM": "NIFTY_FIN_SERVICE",
    "POLICYBZR": "NIFTY_FIN_SERVICE",
    "UNIONBANK": "NIFTY_BANK", "YESBANK": "NIFTY_BANK",
    "CYIENT": "NIFTY_IT", "KPITTECH": "NIFTY_IT", "TATAELXSI": "NIFTY_IT",
    "APLAPOLLO": "NIFTY_INFRA", "CGPOWER": "NIFTY_INFRA", "HFCL": "NIFTY_INFRA",
    "MAZDOCK": "NIFTY_INFRA", "NHPC": "NIFTY_INFRA", "SJVN": "NIFTY_INFRA",
    "SUPREMEIND": "NIFTY_INFRA",
    "LODHA": "NIFTY_REALTY", "PHOENIXLTD": "NIFTY_REALTY", "PRESTIGE": "NIFTY_REALTY",
    "DMART": "NIFTY_CONSUMPTION", "NYKAA": "NIFTY_CONSUMPTION",
    "OIL": "NIFTY_ENERGY",
    "SONACOMS": "NIFTY_AUTO",
    "MANKIND": "NIFTY_PHARMA",
    # Active NSE F&O Universe Sync Additions
    "LTM": "NIFTY_IT", "SAGILITY": "NIFTY_IT",
    "BANKINDIA": "NIFTY_PSUBANK", "INDIANB": "NIFTY_PSUBANK", "MAHABANK": "NIFTY_PSUBANK",
    "KARURVYSYA": "NIFTY_BANK", "UJJIVANSFB": "NIFTY_BANK",
    "360ONE": "NIFTY_FIN_SERVICE", "ANANDRATHI": "NIFTY_FIN_SERVICE",
    "ICICILIFE": "NIFTY_FIN_SERVICE", "MOTILALOFS": "NIFTY_FIN_SERVICE",
    "NAM-INDIA": "NIFTY_FIN_SERVICE", "PNBHOUSING": "NIFTY_FIN_SERVICE",
    "ATHERENERG": "NIFTY_AUTO", "FORCEMOT": "NIFTY_AUTO", "HYUNDAI": "NIFTY_AUTO",
    "TIINDIA": "NIFTY_AUTO", "TMPV": "NIFTY_AUTO", "UNOMINDA": "NIFTY_AUTO",
    "HINDZINC": "NIFTY_METAL",
    "ACUTAAS": "NIFTY_PHARMA", "FORTIS": "NIFTY_PHARMA",
    "GODFRYPHLP": "NIFTY_FMCG", "PATANJALI": "NIFTY_FMCG", "RADICO": "NIFTY_FMCG",
    "ADANIENSOL": "NIFTY_ENERGY", "ADANIGREEN": "NIFTY_ENERGY", "ADANIPOWER": "NIFTY_ENERGY",
    "INOXWIND": "NIFTY_ENERGY", "JSWENERGY": "NIFTY_ENERGY", "PREMIERENE": "NIFTY_ENERGY",
    "SUZLON": "NIFTY_ENERGY", "WAAREEENER": "NIFTY_ENERGY",
    "APARINDS": "NIFTY_INFRA", "BDL": "NIFTY_INFRA", "COCHINSHIP": "NIFTY_INFRA",
    "DATAPATTNS": "NIFTY_INFRA", "ENRIN": "NIFTY_INFRA", "GVT&D": "NIFTY_INFRA",
    "KAYNES": "NIFTY_INFRA", "KEI": "NIFTY_INFRA", "NBCC": "NIFTY_INFRA",
    "POWERINDIA": "NIFTY_INFRA", "RVNL": "NIFTY_INFRA", "SYRMA": "NIFTY_INFRA",
    "AMBER": "NIFTY_CONSUMPTION", "BLUESTARCO": "NIFTY_CONSUMPTION", "ETERNAL": "NIFTY_CONSUMPTION",
    "PGEL": "NIFTY_CONSUMPTION", "SWIGGY": "NIFTY_CONSUMPTION", "VMM": "NIFTY_CONSUMPTION",
    # NSE F&O Additions Effective Dec 30, 2026
    "CUPID": "NIFTY_FMCG",
    "GROWW": "NIFTY_FIN_SERVICE",
    "HBLENGINE": "NIFTY_INFRA",
    "LENSKART": "NIFTY_CONSUMPTION",
    "LLOYDSME": "NIFTY_METAL",
    "TDPOWERSYS": "NIFTY_INFRA",
    "WOCKPHARMA": "NIFTY_PHARMA",
}

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
PARQUET_DEFAULT_PATH = CACHE_DIR / "sector_rotation_daily.parquet"


# =====================================================================
# 2. DATA UTILITIES & CUSTOM MEDIA EQUAL-WEIGHT PROXY
# =====================================================================

def _extract_close_from_raw(raw: pd.DataFrame, ticker: str) -> Optional[pd.Series]:
    """Extracts a clean Close Series for `ticker` from a yfinance MultiIndex or single DataFrame."""
    if raw is None or raw.empty:
        return None
    s = None
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1) if raw.columns.nlevels > 1 else []
        if "Close" in lvl0 and ticker in lvl1:
            s = raw["Close"][ticker]
        elif ticker in lvl0:
            sub = raw[ticker]
            col = "Close" if "Close" in sub.columns else sub.columns[0]
            s = sub[col]
    else:
        col = "Close" if "Close" in raw.columns else ("close" if "close" in raw.columns else None)
        if col:
            s = raw[col]

    if s is None or s.dropna().empty:
        return None
    s = pd.to_numeric(s, errors="coerce").dropna().copy()
    if s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    s.index = pd.to_datetime(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s > 0]


def build_media_equal_weight_proxy(
    constituent_closes: Dict[str, pd.Series],
    constituents: Tuple[str, ...] = MEDIA_PROXY_CONSTITUENTS,
    base_value: float = 100.0
) -> pd.Series:
    """
    Constructs a custom equal-weight index series (base 100) from Media F&O stocks
    since Yahoo Finance `^CNXMEDIA` only provides 1-day spot snapshots.
    """
    valid_series: Dict[str, pd.Series] = {}
    for sym in constituents:
        s = constituent_closes.get(sym)
        if s is not None and len(s.dropna()) >= 20:
            clean = pd.to_numeric(s, errors="coerce").dropna().copy()
            if clean.index.tz is not None:
                clean.index = clean.index.tz_localize(None)
            clean.index = pd.to_datetime(clean.index).normalize()
            clean = clean[~clean.index.duplicated(keep="last")].sort_index()
            clean = clean[clean > 0]
            if not clean.empty:
                valid_series[sym] = clean

    if not valid_series:
        return pd.Series(dtype=float, name="NIFTY_MEDIA")

    df_media = pd.DataFrame(valid_series).sort_index().ffill().dropna(how="any")
    if df_media.empty:
        return pd.Series(dtype=float, name="NIFTY_MEDIA")

    # Equal-weight normalized cumulative index anchored to base_value = 100 on session 0
    normalized = df_media.div(df_media.iloc[0])
    proxy = normalized.mean(axis=1) * float(base_value)
    proxy.name = "NIFTY_MEDIA"
    return proxy


def extract_stock_closes_dict(stock_data: Any) -> Dict[str, pd.Series]:
    """
    Normalizes either:
      - `daily_cache_v2` (Dict[symbol -> OHLCV DataFrame]), OR
      - `fetch_daily_1y_data_v2` (yfinance MultiIndex DataFrame), OR
      - wide Close DataFrame (`columns=symbols`)
    into a clean Dict[symbol -> Close pd.Series].
    """
    closes_dict: Dict[str, pd.Series] = {}
    if stock_data is None:
        return closes_dict

    if isinstance(stock_data, dict):
        for sym, df_s in stock_data.items():
            if df_s is None or not isinstance(df_s, pd.DataFrame) or df_s.empty:
                continue
            clean_sym = str(sym).replace(".NS", "").strip().upper()
            close_col = next((c for c in df_s.columns if str(c).strip().lower() == "close"), None)
            if close_col is None:
                continue
            s = pd.to_numeric(df_s[close_col], errors="coerce").dropna().copy()
            if s.empty:
                continue
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
            s.index = pd.to_datetime(s.index).normalize()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            closes_dict[clean_sym] = s[s > 0]
        return closes_dict

    if isinstance(stock_data, pd.DataFrame) and not stock_data.empty:
        if isinstance(stock_data.columns, pd.MultiIndex):
            lvl0 = stock_data.columns.get_level_values(0)
            lvl1 = stock_data.columns.get_level_values(1) if stock_data.columns.nlevels > 1 else []
            # yfinance format: ('Close', 'RELIANCE.NS') or ('RELIANCE.NS', 'Close')
            if "Close" in lvl0:
                sub = stock_data["Close"]
                for col in sub.columns:
                    clean_sym = str(col).replace(".NS", "").strip().upper()
                    s = pd.to_numeric(sub[col], errors="coerce").dropna().copy()
                    if not s.empty:
                        if s.index.tz is not None:
                            s.index = s.index.tz_localize(None)
                        s.index = pd.to_datetime(s.index).normalize()
                        closes_dict[clean_sym] = s[~s.index.duplicated(keep="last")].sort_index()
            else:
                for t in set(lvl0):
                    sub = stock_data[t]
                    close_col = next((c for c in sub.columns if str(c).strip().lower() == "close"), None)
                    if close_col:
                        clean_sym = str(t).replace(".NS", "").strip().upper()
                        s = pd.to_numeric(sub[close_col], errors="coerce").dropna().copy()
                        if not s.empty:
                            if s.index.tz is not None:
                                s.index = s.index.tz_localize(None)
                            s.index = pd.to_datetime(s.index).normalize()
                            closes_dict[clean_sym] = s[~s.index.duplicated(keep="last")].sort_index()
        else:
            for col in stock_data.columns:
                clean_sym = str(col).replace(".NS", "").strip().upper()
                s = pd.to_numeric(stock_data[col], errors="coerce").dropna().copy()
                if not s.empty:
                    if s.index.tz is not None:
                        s.index = s.index.tz_localize(None)
                    s.index = pd.to_datetime(s.index).normalize()
                    closes_dict[clean_sym] = s[~s.index.duplicated(keep="last")].sort_index()

    return closes_dict


def fetch_rotation_market_data(
    period: str = "6mo",
    benchmark_ticker: str = "^CRSLDX",
    stock_closes_dict: Optional[Dict[str, pd.Series]] = None,
    include_extended_sectors: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Fetches synchronized daily closes for Benchmark + tracked NSE Sectoral Indices
    and builds the equal-weight NIFTY_MEDIA proxy from SUNTV & PVRINOX.
    Returns (sector_closes_df, benchmark_series).
    """
    sector_keys = [
        k for k, meta in SECTOR_INDEX_CONFIG.items()
        if include_extended_sectors or meta.get("spec_core", False)
    ]

    tickers_needed: List[str] = [benchmark_ticker]
    ticker_to_sector: Dict[str, str] = {}
    for k in sector_keys:
        sym = SECTOR_INDEX_CONFIG[k]["feed_symbol"]
        if sym != "CUSTOM_EW_MEDIA":
            tickers_needed.append(sym)
            ticker_to_sector[sym] = k

    # Download Media proxy constituents only if not already provided in stock_closes_dict
    media_missing = []
    for m_sym in MEDIA_PROXY_CONSTITUENTS:
        if not stock_closes_dict or m_sym not in stock_closes_dict:
            media_missing.append(get_yf_symbol(m_sym))
    tickers_needed.extend(media_missing)

    raw = yf.download(
        list(dict.fromkeys(tickers_needed)),
        period=period,
        interval="1d",
        progress=False,
        threads=True,
    )

    bench_s = _extract_close_from_raw(raw, benchmark_ticker)
    if bench_s is None or bench_s.empty:
        raise RuntimeError(f"Failed to retrieve benchmark closes for '{benchmark_ticker}'.")

    sector_series_map: Dict[str, pd.Series] = {}
    for sym, sec_key in ticker_to_sector.items():
        s = _extract_close_from_raw(raw, sym)
        if s is not None and len(s) >= 30:
            sector_series_map[sec_key] = s

    # Synthesize NIFTY_MEDIA equal-weight F&O proxy
    if "NIFTY_MEDIA" in sector_keys:
        media_constituents: Dict[str, pd.Series] = {}
        for m_sym in MEDIA_PROXY_CONSTITUENTS:
            if stock_closes_dict and m_sym in stock_closes_dict:
                media_constituents[m_sym] = stock_closes_dict[m_sym]
            else:
                s_m = _extract_close_from_raw(raw, get_yf_symbol(m_sym))
                if s_m is not None:
                    media_constituents[m_sym] = s_m
        media_proxy = build_media_equal_weight_proxy(media_constituents, MEDIA_PROXY_CONSTITUENTS)
        if not media_proxy.empty:
            sector_series_map["NIFTY_MEDIA"] = media_proxy

    combined = pd.DataFrame(sector_series_map)
    combined["__BENCHMARK__"] = bench_s
    # Forward-fill single-symbol index holidays up to 2 sessions, then inner-align cleanly
    combined = combined.sort_index().ffill(limit=2).dropna(how="any")

    benchmark_aligned = combined["__BENCHMARK__"].copy()
    benchmark_aligned.name = benchmark_ticker
    sector_closes = combined.drop(columns=["__BENCHMARK__"])
    return sector_closes, benchmark_aligned


# =====================================================================
# 3. 4-QUADRANT SECTOR ROTATION & CONFIRMATION MATH
# =====================================================================

def classify_quadrant(rs_ratio: float, rs_momentum: float) -> Tuple[str, str, str]:
    """Maps (RS_Ratio, RS_Momentum) to Quadrant, Institutional Phase, and Swing Action."""
    if pd.isna(rs_ratio) or pd.isna(rs_momentum):
        return "Unknown", "Insufficient Data", "Wait for sufficient history"
    if rs_ratio >= 100.0 and rs_momentum >= 100.0:
        return "Leading", "Markup / Expansion", "Bullish Continuation (Pullbacks to 0.618 / Weekly CPR)"
    if rs_ratio < 100.0 and rs_momentum >= 100.0:
        return "Improving", "Early Accumulation", "Primary Bullish Watchlist (Fresh Golden Pocket / Inside Week)"
    if rs_ratio >= 100.0 and rs_momentum < 100.0:
        return "Weakening", "Early Distribution", "Primary Bearish Watchlist (Monday Weekly R1 Rejections)"
    return "Lagging", "Markdown / Breakdown", "Bearish Continuation (Short rallies into VAH / R1 / 0.618)"


def compute_sector_rotation(
    sector_closes: pd.DataFrame,
    benchmark_close: pd.Series,
    window: int = 14,
    smooth: int = 5,
    rank_lookback: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Reference 4-Quadrant Sector Rotation Engine (per Developer Spec Section 1, 2.1, 5).

    Args:
        sector_closes: DataFrame (index=Datetime, columns=NSE Sector internal keys)
        benchmark_close: Series of Nifty 50 / Nifty 500 daily closes
        window: Rolling Z-score window (default 14)
        smooth: Smoothing / ROC window (default 5)
        rank_lookback: Lookback days for Rank_Delta (default 10)

    Returns:
        (summary_df, history_dict)
    """
    if sector_closes is None or sector_closes.empty or benchmark_close is None or benchmark_close.empty:
        return pd.DataFrame(), {"ratio": pd.DataFrame(), "momentum": pd.DataFrame(), "ranks": pd.DataFrame()}

    # Align indices cleanly
    common_idx = sector_closes.index.intersection(benchmark_close.index)
    sector_df = sector_closes.loc[common_idx].sort_index()
    bench_s = benchmark_close.loc[common_idx].sort_index()

    min_required = window + (2 * smooth) + rank_lookback
    if len(sector_df) < min_required:
        # Adjust rank_lookback safely if history is tight while preserving exact math
        eff_rank_lookback = max(1, min(rank_lookback, len(sector_df) - (window + smooth + 1)))
    else:
        eff_rank_lookback = rank_lookback

    ratio_df = pd.DataFrame(index=sector_df.index)
    mom_df = pd.DataFrame(index=sector_df.index)

    for sector in sector_df.columns:
        rs = (sector_df[sector] / bench_s) * 100.0
        rs_mean = rs.rolling(window).mean()
        rs_std = rs.rolling(window).std().replace(0, np.nan)
        rs_ratio = (100.0 + ((rs - rs_mean) / rs_std) * 10.0).rolling(smooth).mean()

        mom_raw = rs_ratio.pct_change(smooth) * 100.0
        mom_mean = mom_raw.rolling(window).mean()
        mom_std = mom_raw.rolling(window).std().replace(0, np.nan)
        rs_mom = (100.0 + ((mom_raw - mom_mean) / mom_std) * 10.0).rolling(smooth).mean()

        ratio_df[sector] = rs_ratio
        mom_df[sector] = rs_mom

    # Drop leading rows where all momentum entries are NaN
    valid_mom = mom_df.dropna(how="all")
    valid_ratio = ratio_df.loc[valid_mom.index]

    if valid_mom.empty:
        return pd.DataFrame(), {"ratio": ratio_df, "momentum": mom_df, "ranks": pd.DataFrame()}

    # Daily cross-sectional rank by RS-Momentum (Rank 1 = highest momentum)
    ranks = valid_mom.rank(axis=1, ascending=False, method="min")
    curr_ranks = ranks.iloc[-1]
    prev_idx = -(eff_rank_lookback + 1) if len(ranks) > eff_rank_lookback else 0
    prev_ranks = ranks.iloc[prev_idx]

    latest_date = valid_mom.index[-1].strftime("%Y-%m-%d")

    rows = []
    for sector in sector_df.columns:
        c_ratio = float(valid_ratio[sector].iloc[-1]) if pd.notna(valid_ratio[sector].iloc[-1]) else np.nan
        c_mom = float(valid_mom[sector].iloc[-1]) if pd.notna(valid_mom[sector].iloc[-1]) else np.nan
        if pd.isna(c_ratio) or pd.isna(c_mom):
            continue

        c_rank = int(curr_ranks[sector])
        p_rank = int(prev_ranks[sector])
        rank_delta = int(p_rank - c_rank)

        quadrant, phase, swing_action = classify_quadrant(c_ratio, c_mom)
        if quadrant in ("Leading", "Improving"):
            bias = f"Bullish ({'Continuation' if quadrant == 'Leading' else 'Early Rotation'})"
        else:
            bias = f"Bearish ({'Early Rotation' if quadrant == 'Weakening' else 'Continuation'})"

        # 2.1 Rotation Velocity Triggers
        bull_velocity = (rank_delta >= 3) and (quadrant in ("Improving", "Leading"))
        bear_velocity = (rank_delta <= -3) and (quadrant in ("Weakening", "Lagging"))
        if bull_velocity:
            velocity_signal = "🚀 Bullish Rotation (ΔRank ≥ +3)"
        elif bear_velocity:
            velocity_signal = "🔻 Bearish Rotation (ΔRank ≤ -3)"
        else:
            velocity_signal = "Neutral Drift"

        meta = SECTOR_INDEX_CONFIG.get(sector, {})
        rows.append({
            "Sector_Key": sector,
            "Sector_Name": meta.get("name", sector),
            "Feed_Symbol": meta.get("feed_symbol", "N/A"),
            "RS_Ratio": round(c_ratio, 2),
            "RS_Momentum": round(c_mom, 2),
            "Momentum_Rank": c_rank,
            "Prior_Rank": p_rank,
            "Rank_Delta": rank_delta,
            "Quadrant": quadrant,
            "Institutional_Phase": phase,
            "Bias": bias,
            "Velocity_Trigger": velocity_signal,
            "Bullish_Velocity_Trigger": bool(bull_velocity),
            "Bearish_Velocity_Trigger": bool(bear_velocity),
            "Swing_Action": swing_action,
            "Latest_Session": latest_date,
        })

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(by=["Momentum_Rank", "RS_Ratio"], ascending=[True, False]).reset_index(drop=True)

    return summary_df, {"ratio": valid_ratio, "momentum": valid_mom, "ranks": ranks}


def _series_monthly_vah_val(s: pd.Series, bins: int = 24) -> Tuple[float, float]:
    """Compute prior-month (or trailing 21d) Value Area High/Low on a Close series."""
    if s is None or len(s) < 10:
        return np.nan, np.nan
    s_clean = pd.to_numeric(s, errors="coerce").dropna()
    if len(s_clean) < 10:
        return np.nan, np.nan
    if isinstance(s_clean.index, pd.DatetimeIndex):
        pers = s_clean.index.to_period("M")
        prev_ms = sorted({p for p in pers if p < pers[-1]})
        m_slice = s_clean[pers == prev_ms[-1]] if prev_ms else s_clean.tail(21)
    else:
        m_slice = s_clean.tail(21)
    if len(m_slice) < 3:
        m_slice = s_clean.tail(min(21, len(s_clean)))
    lo_px, hi_px = float(m_slice.min()), float(m_slice.max())
    if hi_px <= lo_px:
        return round(hi_px, 2), round(lo_px, 2)
    hist, edges = np.histogram(m_slice.values, bins=bins, range=(lo_px, hi_px))
    if float(hist.sum()) <= 0:
        return round(hi_px, 2), round(lo_px, 2)
    poc_idx = int(np.argmax(hist))
    target_w = 0.70 * float(hist.sum())
    cum_w = float(hist[poc_idx])
    l_i, r_i = poc_idx, poc_idx
    while cum_w < target_w and (l_i > 0 or r_i < len(hist) - 1):
        lw = float(hist[l_i - 1]) if l_i > 0 else -1.0
        rw = float(hist[r_i + 1]) if r_i < len(hist) - 1 else -1.0
        if rw >= lw and r_i < len(hist) - 1:
            r_i += 1
            cum_w += rw
        elif l_i > 0:
            l_i -= 1
            cum_w += lw
        else:
            break
    return round(float(edges[r_i + 1]), 2), round(float(edges[l_i]), 2)


def compute_sector_breadth(
    stock_closes_dict: Dict[str, pd.Series],
    stock_sector_map: Dict[str, str] = STOCK_SECTOR_MAP,
    ema_period: int = 20,
    bullish_min: float = 60.0,
    bearish_max: float = 40.0,
) -> pd.DataFrame:
    """
    Section 2.2 Internal Sector Breadth (Anti-Heavyweight Filter) + Sec 7 Monthly VAH Peer Check:
      Breadth_% = (Count(Close > EMA_20) / Total_Sector_Constituents) * 100
      sector_peers_above_vah_pct = (Count(Close > Monthly VAH) / Total_Sector_Constituents) * 100
    """
    sector_buckets: Dict[str, List[str]] = {}
    for sym, sec in stock_sector_map.items():
        sector_buckets.setdefault(sec, []).append(sym)

    rows = []
    for sec_key, constituents in sector_buckets.items():
        above_count = 0
        above_vah_count = 0
        valid_count = 0
        leaders: List[str] = []
        laggards: List[str] = []

        for sym in constituents:
            s = stock_closes_dict.get(sym)
            if s is None or len(s) < ema_period:
                continue
            ema = s.ewm(span=ema_period, adjust=False).mean()
            last_close = float(s.iloc[-1])
            last_ema = float(ema.iloc[-1])
            valid_count += 1
            if last_close > last_ema:
                above_count += 1
                leaders.append(sym)
            else:
                laggards.append(sym)
            m_vah, _ = _series_monthly_vah_val(s)
            if pd.notna(m_vah) and last_close > float(m_vah):
                above_vah_count += 1

        breadth_pct = (above_count / valid_count * 100.0) if valid_count > 0 else np.nan
        peers_vah_pct = (above_vah_count / valid_count * 100.0) if valid_count > 0 else np.nan
        bull_conf = bool(pd.notna(breadth_pct) and breadth_pct > bullish_min)
        bear_conf = bool(pd.notna(breadth_pct) and breadth_pct < bearish_max)

        if bull_conf:
            breadth_tag = f"🟢 Broad Accumulation (> {bullish_min:.0f}%)"
        elif bear_conf:
            breadth_tag = f"🔴 Broad Distribution (< {bearish_max:.0f}%)"
        elif pd.notna(breadth_pct):
            breadth_tag = f"🟡 Mixed Breadth ({bearish_max:.0f}%–{bullish_min:.0f}%)"
        else:
            breadth_tag = "⚪ No Constituent Data"

        rows.append({
            "Sector_Key": sec_key,
            "Above_EMA20": above_count,
            "Valid_Constituents": valid_count,
            "Total_Mapped": len(constituents),
            "Breadth_%": round(breadth_pct, 1) if pd.notna(breadth_pct) else np.nan,
            "sector_peers_above_vah_pct": round(peers_vah_pct, 1) if pd.notna(peers_vah_pct) else np.nan,
            "Bullish_Breadth_Confirmed": bull_conf,
            "Bearish_Breadth_Confirmed": bear_conf,
            "Breadth_Status": breadth_tag,
            "Sample_Above_EMA20": ", ".join(leaders[:5]),
            "Sample_Below_EMA20": ", ".join(laggards[:5]),
        })

    return pd.DataFrame(rows)


def evaluate_sector_peer_mz_fib_check(
    sector_closes: Optional[pd.DataFrame],
    sector_gates: Optional[Dict[str, Dict[str, Any]]],
    breadth_df: Optional[pd.DataFrame],
) -> Dict[str, Dict[str, Any]]:
    """Spec Sec 7 'No Lone Wolves' Peer Check: Weekly 1.618 Fib wall + Monthly VAH/VAL + peer alignment."""
    gates_out: Dict[str, Dict[str, Any]] = {
        str(k): dict(v) for k, v in (sector_gates or {}).items()
    }
    peer_vah_map: Dict[str, float] = {}
    if breadth_df is not None and not breadth_df.empty and "Sector_Key" in breadth_df.columns:
        for _, br in breadth_df.iterrows():
            sk = str(br.get("Sector_Key", ""))
            pv = pd.to_numeric(br.get("sector_peers_above_vah_pct", np.nan), errors="coerce")
            if sk and pd.notna(pv):
                peer_vah_map[sk] = float(pv)

    if sector_closes is None or not isinstance(sector_closes, pd.DataFrame) or sector_closes.empty:
        for sk, g in gates_out.items():
            pv = peer_vah_map.get(sk, np.nan)
            g["sector_peers_above_vah_pct"] = pv
            g.setdefault("sector_fib_wall", False)
            g.setdefault("sector_peer_warning", "")
        return gates_out

    for sk in set(list(gates_out.keys()) + list(sector_closes.columns)):
        if sk not in sector_closes.columns:
            continue
        s = pd.to_numeric(sector_closes[sk], errors="coerce").dropna()
        if s.empty:
            continue
        curr_c = float(s.iloc[-1])
        sec_vah, sec_val = _series_monthly_vah_val(s)
        sec_above_vah = bool(pd.notna(sec_vah) and curr_c > float(sec_vah))
        sec_below_val = bool(pd.notna(sec_val) and curr_c < float(sec_val))

        # 1.618 Weekly Fib Extension stalling check over trailing base swing
        at_fib_1618 = False
        if isinstance(s.index, pd.DatetimeIndex) and len(s) >= 25:
            w_s = s.resample("W-FRI").agg(["max", "min", "last"]).dropna()
            if len(w_s) >= 6:
                base_w = w_s.iloc[-min(16, len(w_s)):-4] if len(w_s) >= 10 else w_s.iloc[:-2]
                if not base_w.empty:
                    w_hi = float(base_w["max"].max())
                    w_lo = float(base_w["min"].min())
                    w_rng = w_hi - w_lo
                    if w_rng > 0:
                        fib_1618_w = w_lo + 1.618 * w_rng
                        peak_recent = float(w_s["max"].iloc[-2:].max())
                        stalling = curr_c <= peak_recent * 0.998 or curr_c <= float(w_s["last"].iloc[-2])
                        at_fib_1618 = bool((curr_c >= fib_1618_w * 0.985) and stalling)

        peers_vah_pct = peer_vah_map.get(sk, np.nan)
        fib_wall = bool(at_fib_1618 and pd.notna(peers_vah_pct) and float(peers_vah_pct) < 40.0)
        g_entry = gates_out.setdefault(sk, {})
        g_entry["sector_peers_above_vah_pct"] = round(float(peers_vah_pct), 1) if pd.notna(peers_vah_pct) else np.nan
        g_entry["sec_above_monthly_vah"] = sec_above_vah
        g_entry["sec_below_monthly_val"] = sec_below_val
        g_entry["sec_at_weekly_fib_1618"] = at_fib_1618
        g_entry["sector_fib_wall"] = fib_wall
        g_entry["sector_peer_warning"] = "SECTOR_FIB_WALL" if fib_wall else ""

    return gates_out


def merge_rotation_and_breadth(
    rotation_df: pd.DataFrame,
    breadth_df: pd.DataFrame,
    bullish_min: float = 60.0,
    bearish_max: float = 40.0,
) -> pd.DataFrame:
    """
    Combines 4-Quadrant Rotation metrics with Internal Sector Breadth and computes
    top-down Gatekeeper eligibility flags.
    """
    if rotation_df is None or rotation_df.empty:
        return pd.DataFrame()

    if breadth_df is None or breadth_df.empty:
        merged = rotation_df.copy()
        merged["Above_EMA20"] = 0
        merged["Valid_Constituents"] = 0
        merged["Breadth_%"] = np.nan
        merged["Bullish_Breadth_Confirmed"] = False
        merged["Bearish_Breadth_Confirmed"] = False
        merged["Breadth_Status"] = "⚪ No Breadth Data"
    else:
        merged = rotation_df.merge(breadth_df, on="Sector_Key", how="left")

    merged["Bullish_Gate_Pass"] = (
        merged["Quadrant"].isin(["Improving", "Leading"])
        & (pd.to_numeric(merged["Breadth_%"], errors="coerce") > bullish_min)
    )
    merged["Bearish_Gate_Pass"] = (
        merged["Quadrant"].isin(["Weakening", "Lagging"])
        & (pd.to_numeric(merged["Breadth_%"], errors="coerce") < bearish_max)
    )

    def _gate_badge(row):
        if row["Bullish_Gate_Pass"]:
            return "🟢 BULLISH GATE PASS"
        if row["Bearish_Gate_Pass"]:
            return "🔴 BEARISH GATE PASS"
        return "⚪ NO GATE (Mixed/Unconfirmed)"

    merged["Gatekeeper_Status"] = merged.apply(_gate_badge, axis=1)
    return merged


# =====================================================================
# 4. DAILY PARQUET CACHING & FULL PIPELINE RUNNER
# =====================================================================

def _current_ist_session_target() -> str:
    """Returns current IST date string (YYYY-MM-DD)."""
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")


def _get_parquet_path(cache_path: Optional[Path] = None) -> Path:
    path = Path(cache_path) if cache_path else PARQUET_DEFAULT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_rotation_parquet(
    summary_df: pd.DataFrame,
    benchmark_ticker: str,
    cfg: RotationConfig,
    cache_path: Optional[Path] = None
) -> Path:
    """Persists the merged Sector Rotation + Breadth daily snapshot to parquet."""
    path = _get_parquet_path(cache_path)
    out = summary_df.copy()
    out["_meta_benchmark"] = benchmark_ticker
    out["_meta_window"] = cfg.window
    out["_meta_smooth"] = cfg.smooth
    out["_meta_rank_lookback"] = cfg.rank_lookback
    out["_meta_ema"] = cfg.breadth_ema_period
    out["_meta_bull_min"] = cfg.bullish_breadth_min
    out["_meta_bear_max"] = cfg.bearish_breadth_max
    out["_meta_cached_ist_date"] = _current_ist_session_target()
    out["_meta_schema_v"] = 3
    out.to_parquet(path, index=False)
    return path


def load_rotation_parquet(
    benchmark_ticker: str,
    cfg: RotationConfig,
    cache_path: Optional[Path] = None
) -> Optional[pd.DataFrame]:
    """
    Loads daily parquet snapshot if valid for today's IST date and matching config parameters.
    Refreshes if today >= 16:00 IST and snapshot wasn't written after 16:00 IST,
    or if parameters changed.
    """
    path = _get_parquet_path(cache_path)
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if df.empty or "_meta_cached_ist_date" not in df.columns or "_meta_schema_v" not in df.columns or int(df["_meta_schema_v"].iloc[0]) < 3:
            return None

        now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
        today_str = now_ist.strftime("%Y-%m-%d")
        mtime_ist = datetime.fromtimestamp(path.stat().st_mtime, ZoneInfo("Asia/Kolkata"))

        # Check date match
        if str(df["_meta_cached_ist_date"].iloc[0]) != today_str:
            return None
        # If market has closed today (>= 16:00 IST), ensure cache was refreshed post-close
        if now_ist.hour >= 16 and mtime_ist.date() == now_ist.date() and mtime_ist.hour < 16:
            return None

        # Validate matching parameters
        if (
            str(df["_meta_benchmark"].iloc[0]) != benchmark_ticker
            or int(df["_meta_window"].iloc[0]) != int(cfg.window)
            or int(df["_meta_smooth"].iloc[0]) != int(cfg.smooth)
            or int(df["_meta_rank_lookback"].iloc[0]) != int(cfg.rank_lookback)
            or int(df["_meta_ema"].iloc[0]) != int(cfg.breadth_ema_period)
            or float(df["_meta_bull_min"].iloc[0]) != float(cfg.bullish_breadth_min)
            or float(df["_meta_bear_max"].iloc[0]) != float(cfg.bearish_breadth_max)
        ):
            return None

        meta_cols = [c for c in df.columns if c.startswith("_meta_")]
        return df.drop(columns=meta_cols)
    except Exception:
        return None


def run_sector_rotation_pipeline(
    cfg: RotationConfig = RotationConfig(),
    daily_stock_data: Any = None,
    period: str = "1y",
    include_extended_sectors: bool = True,
    use_parquet_cache: bool = True,
    force_refresh: bool = False,
    parquet_path: Optional[Path] = None,
    require_30w_slope: bool = True,
    slope_threshold_pct: float = 0.25,
    bypass_30w_early_dist: bool = False,
) -> Dict[str, Any]:
    """
    Full Sector Rotation & Internal Breadth execution pipeline.
    Downloads/reuses daily F&O constituent closes + Sector Indices, computes RRG rotation,
    computes Internal Sector Breadth, merges, and caches to `sector_rotation_daily.parquet`.
    """
    stock_closes_dict = extract_stock_closes_dict(daily_stock_data)

    # Ensure we have daily stock closes for Breadth_% across all mapped F&O constituents
    if len(stock_closes_dict) < 100:
        from screener_v2_engine import fetch_daily_1y_data_v2
        raw_1y = fetch_daily_1y_data_v2(VERIFIED_FO_STOCKS)
        stock_closes_dict = extract_stock_closes_dict(raw_1y)

    sector_closes, benchmark_s = fetch_rotation_market_data(
        period=period,
        benchmark_ticker=cfg.benchmark_ticker,
        stock_closes_dict=stock_closes_dict,
        include_extended_sectors=include_extended_sectors,
    )

    rot_df, history_dict = compute_sector_rotation(
        sector_closes=sector_closes,
        benchmark_close=benchmark_s,
        window=cfg.window,
        smooth=cfg.smooth,
        rank_lookback=cfg.rank_lookback,
    )

    import dual_30w_sma_gatekeeper_engine as d30w
    sector_gates = d30w.evaluate_sector_30w_gates(
        sector_closes=sector_closes,
        require_slope=require_30w_slope,
        slope_threshold_pct=slope_threshold_pct,
        is_backtest=False,
    )
    breadth_df = compute_sector_breadth(
        stock_closes_dict=stock_closes_dict,
        stock_sector_map=STOCK_SECTOR_MAP,
        ema_period=cfg.breadth_ema_period,
        bullish_min=cfg.bullish_breadth_min,
        bearish_max=cfg.bearish_breadth_max,
    )
    sector_gates = evaluate_sector_peer_mz_fib_check(
        sector_closes=sector_closes,
        sector_gates=sector_gates,
        breadth_df=breadth_df,
    )
    if use_parquet_cache and sector_gates:
        try:
            d30w.save_sector_gates_parquet(
                sector_gates,
                benchmark_ticker=cfg.benchmark_ticker,
                require_slope=require_30w_slope,
                slope_threshold_pct=slope_threshold_pct,
            )
        except Exception:
            pass

    cached_df = None
    if use_parquet_cache and not force_refresh:
        cached_df = load_rotation_parquet(cfg.benchmark_ticker, cfg, cache_path=parquet_path)

    if cached_df is not None and len(cached_df) == len(rot_df):
        merged_df = cached_df
    else:
        merged_df = merge_rotation_and_breadth(
            rot_df,
            breadth_df,
            bullish_min=cfg.bullish_breadth_min,
            bearish_max=cfg.bearish_breadth_max,
        )
        if not merged_df.empty:
            regimes, smas, dists, statuses, slopes, verdicts, actions = [], [], [], [], [], [], []
            for _, r in merged_df.iterrows():
                sk = str(r.get("Sector_Key", ""))
                qd = str(r.get("Quadrant", ""))
                g = sector_gates.get(sk, {})
                reg = str(g.get("regime", "INSUFFICIENT_DATA"))
                mat = d30w.classify_sector_30w_rotation_matrix(reg, qd, bypass_30w_early_dist=bypass_30w_early_dist)
                regimes.append(reg)
                smas.append(g.get("sma_30w", np.nan))
                dists.append(g.get("dist_pct", np.nan))
                statuses.append(str(g.get("status_label", "Insufficient (<30W)")))
                slopes.append(str(g.get("slope", "FLAT")))
                verdicts.append(mat["macro_verdict"])
                actions.append(mat["routing_action"])
            merged_df["Sector_30W_Regime"] = regimes
            merged_df["Sector_30W_SMA"] = smas
            merged_df["Sector_30W_Dist%"] = dists
            merged_df["30W_SMA_Status"] = statuses
            merged_df["Sector_30W_Slope"] = slopes
            merged_df["Stage0_Matrix_Verdict"] = verdicts
            merged_df["Stage0_Routing_Action"] = actions

        if use_parquet_cache and not merged_df.empty:
            try:
                save_rotation_parquet(merged_df, cfg.benchmark_ticker, cfg, cache_path=parquet_path)
            except Exception:
                pass

    if not merged_df.empty:
        merged_df["Peers_Above_VAH%"] = [
            sector_gates.get(str(sk), {}).get("sector_peers_above_vah_pct", np.nan)
            for sk in merged_df["Sector_Key"]
        ]
        merged_df["Sector_Fib_Wall"] = [
            bool(sector_gates.get(str(sk), {}).get("sector_fib_wall", False))
            for sk in merged_df["Sector_Key"]
        ]

    return {
        "summary_df": merged_df,
        "history_dict": history_dict,
        "sector_closes": sector_closes,
        "benchmark_close": benchmark_s,
        "sector_gates": sector_gates,
        "latest_session": merged_df["Latest_Session"].iloc[0] if not merged_df.empty else "N/A",
    }


# =====================================================================
# 5. SCREENER V2 TOP-DOWN GATEKEEPER & ANNOTATION
# =====================================================================

def annotate_stocks_with_sector_rotation(
    df_stocks: pd.DataFrame,
    rotation_summary_df: pd.DataFrame,
    symbol_col: str = "Symbol",
) -> pd.DataFrame:
    """
    Annotates any stock DataFrame (Screener V2, Monday R1, etc.) with its
    Parent Sector, Quadrant, RS_Ratio, RS_Momentum, Rank_Delta, Breadth_%, and Gatekeeper status.
    """
    if df_stocks is None or df_stocks.empty or symbol_col not in df_stocks.columns:
        return df_stocks

    out = df_stocks.copy()
    sec_lookup: Dict[str, Dict[str, Any]] = {}
    if rotation_summary_df is not None and not rotation_summary_df.empty:
        for _, r in rotation_summary_df.iterrows():
            sec_lookup[r["Sector_Key"]] = r.to_dict()

    parent_sectors = []
    quadrants = []
    rs_ratios = []
    rs_moms = []
    rank_deltas = []
    breadths = []
    bull_gates = []
    bear_gates = []
    gate_statuses = []

    for sym in out[symbol_col]:
        clean_sym = str(sym).replace(".NS", "").strip().upper()
        sec_key = STOCK_SECTOR_MAP.get(clean_sym, "Unmapped")
        sec_info = sec_lookup.get(sec_key)
        if sec_info:
            parent_sectors.append(sec_info.get("Sector_Name", sec_key))
            quadrants.append(sec_info.get("Quadrant", "Unknown"))
            rs_ratios.append(sec_info.get("RS_Ratio", np.nan))
            rs_moms.append(sec_info.get("RS_Momentum", np.nan))
            rank_deltas.append(sec_info.get("Rank_Delta", 0))
            breadths.append(sec_info.get("Breadth_%", np.nan))
            bull_gates.append(bool(sec_info.get("Bullish_Gate_Pass", False)))
            bear_gates.append(bool(sec_info.get("Bearish_Gate_Pass", False)))
            gate_statuses.append(sec_info.get("Gatekeeper_Status", "⚪ N/A"))
        else:
            parent_sectors.append(sec_key)
            quadrants.append("Unknown")
            rs_ratios.append(np.nan)
            rs_moms.append(np.nan)
            rank_deltas.append(0)
            breadths.append(np.nan)
            bull_gates.append(False)
            bear_gates.append(False)
            gate_statuses.append("⚪ Unmapped Sector")

    out["Parent_Sector"] = parent_sectors
    out["Sector_Quadrant"] = quadrants
    out["Sector_RS_Ratio"] = rs_ratios
    out["Sector_RS_Momentum"] = rs_moms
    out["Sector_Rank_Delta"] = rank_deltas
    out["Sector_Breadth%"] = breadths
    out["Sector_Bull_Gate"] = bull_gates
    out["Sector_Bear_Gate"] = bear_gates
    out["Sector_Gate_Status"] = gate_statuses
    return out


def apply_sector_gatekeeper(
    df_stocks: pd.DataFrame,
    gate_mode: str = "Off (Show All Stocks)",
) -> pd.DataFrame:
    """
    Top-Down Screener V2 Gatekeeper:
      - "Bullish Gatekeeper (Improving/Leading + Breadth > 60%)" -> Keeps stocks passing Sector_Bull_Gate
      - "Bearish Gatekeeper (Weakening/Lagging + Breadth < 40%)" -> Keeps stocks passing Sector_Bear_Gate
      - "Dual Directional Gatekeeper (Bullish or Bearish Confirmed)" -> Keeps stocks passing either active directional gate
      - "Off (Show All Stocks)" -> Returns df unmodified (still annotated with sector metrics)
    """
    if df_stocks is None or df_stocks.empty:
        return df_stocks

    mode_lower = gate_mode.lower()
    if "off" in mode_lower:
        return df_stocks

    if "bullish" in mode_lower and "dual" not in mode_lower:
        if "Sector_Bull_Gate" in df_stocks.columns:
            return df_stocks[df_stocks["Sector_Bull_Gate"] == True].copy()
    elif "bearish" in mode_lower and "dual" not in mode_lower:
        if "Sector_Bear_Gate" in df_stocks.columns:
            return df_stocks[df_stocks["Sector_Bear_Gate"] == True].copy()
    elif "dual" in mode_lower:
        if "Sector_Bull_Gate" in df_stocks.columns and "Sector_Bear_Gate" in df_stocks.columns:
            mask = (df_stocks["Sector_Bull_Gate"] == True) | (df_stocks["Sector_Bear_Gate"] == True)
            return df_stocks[mask].copy()

    return df_stocks
