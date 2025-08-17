#!/usr/bin/env python3
"""
scripts/run_pipeline.py

Build earnings panel, fetch prices, compute price features (long format),
and merge earnings -> nearest prior price features.

Usage example:
python3 -m scripts.run_pipeline --tickers data/my_tickers.csv --start 2010-01-01 --end 2024-12-27
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import time

from src.data import fetch_prices_yf, build_earnings_panel, label_beats

OUTDIR = Path("output")
OUTDIR.mkdir(exist_ok=True)

def add_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    prices: DataFrame indexed by UTC datetimes, columns are tickers -> numeric prices.
    Returns: long DataFrame with columns ['date','ticker','ret_1d','ret_5d','vol_20d']
    """
    # sanity: prices index must be datetimes
    prices = prices.sort_index()
    prices.index = pd.to_datetime(prices.index, errors="coerce", utc=True)

    # daily returns and 5-day returns
    ret_1d = prices.pct_change().fillna(0.0)
    ret_5d = prices.pct_change(periods=5).fillna(0.0)

    # rolling 20-day vol of daily returns (annualized)
    vol_20d = ret_1d.rolling(window=20, min_periods=2).std().fillna(0.0) * (252 ** 0.5)

    # helper to melt a wide df (index -> date column) into long
    def melt_feat(df: pd.DataFrame, name: str) -> pd.DataFrame:
        tmp = df.reset_index().rename(columns={df.index.name if df.index.name else 'index': 'date'})
        # ensure date column name is 'date'
        if tmp.columns[0] != 'date':
            tmp = tmp.rename(columns={tmp.columns[0]: 'date'})
        tmp = tmp.melt(id_vars='date', var_name='ticker', value_name=name)
        tmp['date'] = pd.to_datetime(tmp['date'], errors='coerce', utc=True)
        return tmp

    m1 = melt_feat(ret_1d, 'ret_1d')
    m5 = melt_feat(ret_5d, 'ret_5d')
    mv = melt_feat(vol_20d, 'vol_20d')

    # merge the feature long tables
    merged = m1.merge(m5, on=['date','ticker'], how='outer').merge(mv, on=['date','ticker'], how='outer')
    # fill any remaining numeric NaNs with 0.0 (you can tighten if you want)
    for col in ['ret_1d','ret_5d','vol_20d']:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0.0)
    return merged

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tickers", type=str, default="data/my_tickers.csv")
    p.add_argument("--start", type=str, required=True)
    p.add_argument("--end", type=str, required=True)
    args = p.parse_args()

    # load tickers
    tickers_path = Path(args.tickers)
    if not tickers_path.exists():
        raise SystemExit(f"Tickers file not found: {tickers_path}")
    try:
        df_t = pd.read_csv(tickers_path)
        if "ticker" in df_t.columns:
            tickers = df_t["ticker"].dropna().astype(str).tolist()
        else:
            tickers = df_t.iloc[:,0].dropna().astype(str).tolist()
    except Exception:
        tickers = [line.strip() for line in tickers_path.read_text().splitlines() if line.strip()]

    print("[INFO] Processing tickers:", tickers)

    # build earnings panel (AV if key set, otherwise yfinance fallback)
    earn = build_earnings_panel(tickers, start=args.start, end=args.end)
    if earn is None or earn.empty:
        raise SystemExit("[ERROR] No earnings data fetched. Exiting.")
    earn = label_beats(earn)
    out_earn = OUTDIR / "earnings_panel.csv"
    earn.to_csv(out_earn, index=False)
    print(f"[INFO] saved earnings panel to {out_earn} (rows={len(earn)})")

    # fetch prices (DataFrame indexed by datetime, columns tickers)
    prices = fetch_prices_yf(tickers, start=args.start, end=args.end)
    if prices is None or prices.empty:
        raise SystemExit("[ERROR] No price data fetched. Exiting.")
    out_prices = OUTDIR / "prices.csv"
    prices.to_csv(out_prices)
    print(f"[INFO] saved price table to {out_prices}")

    # compute price features (pass prices *with index* — NOT reset_index)
    price_feats_long = add_price_features(prices)
    out_pf = OUTDIR / "price_features_long.csv"
    price_feats_long.to_csv(out_pf, index=False)
    print(f"[INFO] saved price features (long) to {out_pf}")

    # merge: align earnings (earnings_date) to latest price_date <= earnings_date (per ticker)
    if "fiscalDateEnding" in earn.columns and "earnings_date" not in earn.columns:
        earn = earn.rename(columns={"fiscalDateEnding":"earnings_date"})
    if "earnings_date" not in earn.columns:
        raise SystemExit("[ERROR] earnings panel lacks earnings_date column.")

    earn["earnings_date"] = pd.to_datetime(earn["earnings_date"], errors="coerce", utc=True)
    price_feats_long["date"] = pd.to_datetime(price_feats_long["date"], errors="coerce", utc=True)

    # prepare per-ticker merge_asof (left=earn, right=price_feats_long renamed price_date)
    pf = price_feats_long.rename(columns={"date":"price_date"})
    earn_sorted = earn.sort_values(["ticker","earnings_date"]).reset_index(drop=True)
    pf_sorted = pf.sort_values(["ticker","price_date"]).reset_index(drop=True)

    merged_rows = []
    for t in sorted(set(earn_sorted["ticker"].dropna())):
        e_t = earn_sorted[earn_sorted["ticker"]==t].sort_values("earnings_date")
        p_t = pf_sorted[pf_sorted["ticker"]==t].sort_values("price_date")
        if e_t.empty or p_t.empty:
            continue
        m = pd.merge_asof(e_t, p_t, left_on="earnings_date", right_on="price_date",
                          direction="backward", tolerance=pd.Timedelta("7D"))
        merged_rows.append(m)
    if not merged_rows:
        raise SystemExit("[ERROR] Merge produced no rows. Check price/earnings coverage.")
    merged_panel = pd.concat(merged_rows, ignore_index=True, sort=False)

    out_merged = OUTDIR / "merged_panel.csv"
    merged_panel.to_csv(out_merged, index=False)
    print(f"[INFO] saved merged panel to {out_merged} (rows={len(merged_panel)})")
    print("[INFO] Pipeline finished successfully.")

if __name__ == "__main__":
    main()
