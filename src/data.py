# src/data.py
"""
Robust data utilities for the earnings-surprise project.

Functions:
- fetch_prices_yf(tickers, start, end, retries=3, threads=False)
- fetch_earnings_alphavantage(ticker, api_key=None, timeout=30)
- build_earnings_panel(tickers, start, end, api_key=None, av_backoff=12)
- label_beats(df)

Notes:
- This module tries AlphaVantage for earnings if ALPHAVANTAGE_API_KEY is available,
  otherwise attempts a best-effort fallback to yfinance (may not have estimates).
- Price fetching uses yfinance with threads=False by default and retries/backoff.
"""
import os
import time
import logging
from typing import List, Optional
import pandas as pd
import requests

import yfinance as yf

_LOG = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def _safe_yf_download(tickers: List[str], start: str, end: str, retries: int = 3, threads: bool = False):
    """
    Try to download using yf.download with retries and fallback to per-ticker downloads.
    Returns a DataFrame indexed by UTC datetimes, columns = tickers.
    """
    if not tickers:
        return pd.DataFrame()

    tickers_str = " ".join(tickers)
    backoff = 1.0
    for attempt in range(1, retries + 1):
        try:
            _LOG.info("Attempting yf.download (group) for %d tickers (attempt %d)", len(tickers), attempt)
            df = yf.download(tickers, start=start, end=end, progress=False, threads=threads, auto_adjust=True)
            # adapt to various yfinance shapes:
            # if multiindex columns (Price x Ticker), try to take 'Close'/'Adj Close'
            if isinstance(df.columns, pd.MultiIndex):
                lvl0 = list(df.columns.levels[0])
                # prefer 'Adj Close' if present, else 'Close'
                if "Adj Close" in lvl0:
                    prices = df["Adj Close"]
                elif "Close" in lvl0:
                    prices = df["Close"]
                else:
                    # Try second level pivot (some versions invert levels)
                    # Attempt to collapse by picking numeric columns and removing OHLC columns
                    possible = []
                    for col in df.columns:
                        # keep columns that look numeric (float)
                        if df[col].dtype.kind in "fiu":
                            possible.append(col)
                    if not possible:
                        raise ValueError("No numeric price column found in yf.download result.")
                    prices = df[possible].copy()
                    # rename cols to ticker names where possible
                    prices.columns = [c[1] if isinstance(c, tuple) and len(c) > 1 else c for c in prices.columns]
            else:
                # single-level columns: may contain 'Close', 'Adj Close', etc.
                if "Adj Close" in df.columns:
                    prices = df["Adj Close"]
                elif "Close" in df.columns:
                    prices = df["Close"]
                else:
                    # Try to drop non-numeric columns and interpret remaining as price series
                    numeric_cols = [c for c in df.columns if df[c].dtype.kind in "fiu"]
                    if not numeric_cols:
                        raise ValueError("No numeric price column found in yf.download result.")
                    prices = df[numeric_cols].copy()
            # Ensure we have a DataFrame (for single ticker might be Series)
            if isinstance(prices, pd.Series):
                prices = prices.to_frame()
            prices.columns = [str(c) for c in prices.columns]
            prices.index = pd.to_datetime(prices.index, errors="coerce", utc=True)
            # drop rows where index couldn't be parsed
            prices = prices[~prices.index.isna()]
            if prices.empty:
                raise ValueError("yf.download returned empty prices.")
            return prices
        except Exception as e:
            _LOG.warning("yf.download group attempt %d failed: %s", attempt, e)
            time.sleep(backoff)
            backoff *= 2.0

    # fallback: per-ticker downloads (slower but more robust)
    _LOG.info("Falling back to per-ticker downloads (slower).")
    frames = []
    for t in tickers:
        backoff = 1.0
        ok = False
        for attempt in range(1, retries + 1):
            try:
                _LOG.info("Downloading ticker %s (attempt %d)", t, attempt)
                df = yf.download(t, start=start, end=end, progress=False, threads=False, auto_adjust=True)
                # same extraction logic for single-ticker
                if df is None or df.empty:
                    raise ValueError("no price data")
                if "Adj Close" in df.columns:
                    s = df["Adj Close"]
                elif "Close" in df.columns:
                    s = df["Close"]
                else:
                    numeric_cols = [c for c in df.columns if df[c].dtype.kind in "fiu"]
                    if not numeric_cols:
                        raise ValueError("no numeric price col")
                    s = df[numeric_cols[0]]
                s = s.rename(t)
                s.index = pd.to_datetime(s.index, errors="coerce", utc=True)
                s = s[~s.index.isna()]
                frames.append(s)
                ok = True
                break
            except Exception as e:
                _LOG.warning("Failed %s attempt %d: %s", t, attempt, e)
                time.sleep(backoff)
                backoff *= 2.0
        if not ok:
            _LOG.error("Failed to download ticker %s after %d attempts; skipping.", t, retries)

    if not frames:
        return pd.DataFrame()
    # combine series into a single DataFrame aligned by datetime
    prices = pd.concat(frames, axis=1).sort_index()
    return prices


def fetch_prices_yf(tickers: List[str], start: str, end: str, retries: int = 3, threads: bool = False) -> pd.DataFrame:
    """
    Public wrapper for price download. Returns prices DataFrame indexed by UTC datetimes with tickers as columns.
    """
    tickers = [t for t in tickers if t and isinstance(t, str)]
    if not tickers:
        return pd.DataFrame()
    prices = _safe_yf_download(tickers, start, end, retries=retries, threads=threads)
    if prices is None or prices.empty:
        raise ValueError("[ERROR] No price data fetched. Exiting.")
    # forward/backfill small gaps to reduce NaNs (safe default)
    prices = prices.sort_index().ffill().bfill()
    return prices


def fetch_earnings_alphavantage(ticker: str, api_key: Optional[str] = None, timeout: int = 30) -> pd.DataFrame:
    """
    Fetch historical quarterly earnings from Alpha Vantage EARNINGS endpoint.
    Returns DataFrame with columns including fiscalDateEnding, reportedEPS, estimatedEPS, surprise, surprisePercentage.
    """
    api_key = api_key or os.getenv("ALPHAVANTAGE_API_KEY", "")
    if not api_key:
        raise ValueError("Set ALPHAVANTAGE_API_KEY env var or pass api_key.")
    url = f"https://www.alphavantage.co/query?function=EARNINGS&symbol={ticker}&apikey={api_key}"
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        js = r.json()
        q = js.get("quarterlyEarnings", []) or []
        df = pd.DataFrame(q)
        if df.empty:
            return df
        # normalize dtypes
        for col in ["reportedEPS", "estimatedEPS", "surprise", "surprisePercentage"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "fiscalDateEnding" in df.columns:
            df["fiscalDateEnding"] = pd.to_datetime(df["fiscalDateEnding"], errors="coerce")
        return df
    except Exception as e:
        _LOG.warning("AlphaVantage fetch failed for %s: %s", ticker, e)
        return pd.DataFrame()


def _fetch_earnings_yf_best_effort(ticker: str) -> pd.DataFrame:
    """
    Best-effort earnings extraction via yfinance. yfinance does not reliably provide estimates,
    so this returns available quarterly info (may only include fiscal dates and single reported metric).
    We'll attempt to compute EPS by dividing Net Income by sharesOutstanding when possible.
    """
    try:
        t = yf.Ticker(ticker)
        # Try ticker.quarterly_financials or quarterly_earnings
        # quarterly_earnings (if present) tends to have columns like Revenue / Earnings
        # We attempt multiple fallbacks and return a DataFrame with fiscalDateEnding + reportedEPS where possible.
        # 1) Try the built-in 'earnings' or 'quarterly_earnings'
        q = None
        try:
            q = getattr(t, "quarterly_earnings", None)
            if q is None or q.empty:
                q = getattr(t, "earnings", None)
        except Exception:
            q = None

        if q is not None and not q.empty:
            # many yfinance shapes; attempt to coerce to fiscalDateEnding & reportedEPS
            q = q.reset_index()
            if "Earnings" in q.columns:
                q = q.rename(columns={"Earnings": "reportedEPS", "Quarter": "fiscalDateEnding"})
            # if we have a 'Quarter' or index we try to parse to date; else leave as-is
            if "fiscalDateEnding" in q.columns:
                q["fiscalDateEnding"] = pd.to_datetime(q["fiscalDateEnding"], errors="coerce")
            return q

        # 2) Try to approximate EPS from quarterly financial statements
        fin = getattr(t, "quarterly_financials", None)
        bs = getattr(t, "quarterly_balance_sheet", None)
        if fin is not None and not fin.empty:
            # fin is a DataFrame columns are periods; try to extract 'Net Income'
            # yfinance shapes vary a lot; we'll attempt to pivot
            fin_t = fin.T.reset_index().rename(columns={"index": "fiscalDateEnding"})
            # find a column that contains 'Net Income' (by name)
            matches = [c for c in fin_t.columns if "Net Income" in str(c)]
            if matches:
                # use first match
                fin_t = fin_t[["fiscalDateEnding", matches[0]]].rename(columns={matches[0]: "net_income"})
                # try to extract sharesOutstanding from info if available
                info = t.info or {}
                shares = info.get("sharesOutstanding", None)
                if shares:
                    fin_t["reportedEPS"] = pd.to_numeric(fin_t["net_income"], errors="coerce") / float(shares)
                    fin_t["fiscalDateEnding"] = pd.to_datetime(fin_t["fiscalDateEnding"], errors="coerce")
                    return fin_t[["fiscalDateEnding", "reportedEPS"]]
        return pd.DataFrame()
    except Exception as e:
        _LOG.warning("yfinance earnings fallback failed for %s: %s", ticker, e)
        return pd.DataFrame()


def build_earnings_panel(tickers: List[str], start: Optional[str] = None, end: Optional[str] = None,
                         api_key: Optional[str] = None, av_backoff: int = 12) -> pd.DataFrame:
    """
    Build a panel of earnings (quarterly) for the given tickers.
    Prefers AlphaVantage (if API key present). If AV fails or no key, tries best-effort yfinance fallback.
    Returns a DataFrame with at least fiscalDateEnding and reportedEPS columns when possible.
    """
    all_data = []
    api_key = api_key or os.getenv("ALPHAVANTAGE_API_KEY", "")
    for t in tickers:
        _LOG.info("Fetching earnings for %s ...", t)
        df = pd.DataFrame()
        # Try AlphaVantage first if key
        if api_key:
            df = fetch_earnings_alphavantage(t, api_key=api_key)
            if df is None or df.empty:
                _LOG.warning("%s: no AV data or timed out; falling back to yfinance", t)
            else:
                # normalize column names to a common set
                if "fiscalDateEnding" in df.columns:
                    df["fiscalDateEnding"] = pd.to_datetime(df["fiscalDateEnding"], errors="coerce")
                all_data.append(df.assign(ticker=t))
                # respect rate limit for free tier
                time.sleep(av_backoff)
                continue

        # Fall back to yfinance best-effort
        df_yf = _fetch_earnings_yf_best_effort(t)
        if df_yf is not None and not df_yf.empty:
            df_yf = df_yf.copy()
            df_yf["ticker"] = t
            # Try to standardize column names to reportedEPS / estimatedEPS if present
            for col in df_yf.columns:
                if col.lower() in ("eps", "earnings", "reportedeps"):
                    df_yf = df_yf.rename(columns={col: "reportedEPS"})
            # If only net_income & shares known, compute EPS already done in the fallback
            all_data.append(df_yf)
        else:
            _LOG.warning("%s: No earnings data from AlphaVantage or yfinance. Skipping.", t)

    if not all_data:
        _LOG.error("No tickers returned data.")
        return pd.DataFrame()

    df_panel = pd.concat(all_data, ignore_index=True, sort=False)
    # try to coerce common fields
    if "fiscalDateEnding" in df_panel.columns:
        df_panel["fiscalDateEnding"] = pd.to_datetime(df_panel["fiscalDateEnding"], errors="coerce")
    # canonicalize reportedEPS and estimatedEPS to numeric
    for col in ["reportedEPS", "estimatedEPS", "surprise", "surprisePercentage"]:
        if col in df_panel.columns:
            df_panel[col] = pd.to_numeric(df_panel[col], errors="coerce")
    _LOG.info("Built earnings panel with %d rows.", len(df_panel))
    return df_panel


def label_beats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds boolean/int 'beat' column and 'surprise_pct'.
    beat = 1 if reportedEPS >= estimatedEPS
    surprise_pct = abs(reported - estimated) / abs(estimated)
    If estimatedEPS missing, beat is NaN (we don't fabricate labels).
    """
    df = df.copy()
    if "reportedEPS" not in df.columns:
        _LOG.warning("label_beats: reportedEPS column missing.")
        df["beat"] = pd.NA
        df["surprise_pct"] = pd.NA
        return df
    if "estimatedEPS" not in df.columns:
        _LOG.warning("label_beats: estimatedEPS missing; beat will be NaN.")
        df["beat"] = pd.NA
        df["surprise_pct"] = pd.NA
        return df

    df["beat"] = (df["reportedEPS"] >= df["estimatedEPS"]).astype("Int64")
    df["surprise_pct"] = (df["reportedEPS"] - df["estimatedEPS"]).abs() / df["estimatedEPS"].abs()
    return df
