#!/usr/bin/env python3
"""
scripts/clean_merge.py

Usage:
  python3 scripts/clean_merge.py --merged output/merged_panel.csv --prices output/prices.csv --out output/merged_panel_clean.csv [--replace]

This script loads a merged panel (or earnings panel) and prices CSV, coerces date columns
to UTC datetimes (errors -> NaT), prints safe min/max ranges, and writes a cleaned merged CSV.
"""
import argparse
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

DATE_CANDIDATES = [
    "earnings_date", "fiscalDateEnding", "date", "price_date", "priceDate", "reportDate"
]

def clean_dates_in_df(df: pd.DataFrame, cols=None):
    cols = cols or DATE_CANDIDATES
    df = df.copy()
    for c in cols:
        if c in df.columns:
            # parse as UTC, coerce bad values to NaT
            try:
                df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)
            except Exception:
                # fallback: parse without utc then localize
                df[c] = pd.to_datetime(df[c], errors="coerce")
                try:
                    df[c] = df[c].dt.tz_localize("UTC")
                except Exception:
                    pass
    return df

def safe_minmax(series: pd.Series):
    if series.empty:
        return None, None
    try:
        mn = series.min(skipna=True)
        mx = series.max(skipna=True)
        return mn, mx
    except Exception:
        # coerce to datetime then try
        s2 = pd.to_datetime(series, errors="coerce", utc=True)
        return s2.min(skipna=True), s2.max(skipna=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merged", required=True, help="Path to merged_panel.csv or earnings_panel.csv")
    p.add_argument("--prices", required=False, help="Optional prices CSV path (used for printing price index range)")
    p.add_argument("--out", required=False, default="output/merged_panel_clean.csv", help="Output cleaned merged CSV")
    p.add_argument("--replace", action="store_true", help="If set, replace the input merged file with cleaned output")
    args = p.parse_args()

    merged_path = Path(args.merged)
    if not merged_path.exists():
        print(f"[ERROR] merged file not found: {merged_path}", file=sys.stderr)
        sys.exit(2)

    print(f"[INFO] Loading merged panel: {merged_path}")
    merged = pd.read_csv(merged_path, low_memory=False)

    print("[INFO] Cleaning date columns (coerce->NaT, utc=True)...")
    merged = clean_dates_in_df(merged)

    print("[INFO] Safe date ranges (columns present):")
    for col in DATE_CANDIDATES:
        if col in merged.columns:
            mn, mx = safe_minmax(merged[col])
            print(f"  {col}: min={mn}  max={mx}")

    # optionally inspect price file
    if args.prices:
        prices_path = Path(args.prices)
        if prices_path.exists():
            print(f"[INFO] Loading prices (for index range): {prices_path}")
            prices = pd.read_csv(prices_path, index_col=0)
            try:
                idx = pd.to_datetime(prices.index, errors="coerce", utc=True)
                idx = idx.dropna()
                print(f"  prices index min/max: {idx.min()} / {idx.max()}")
            except Exception as e:
                print("  could not parse prices index:", e)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    print(f"[INFO] Saved cleaned merged file -> {out_path}")

    if args.replace:
        # overwrite original
        bak = merged_path.with_suffix(".bak.csv")
        print(f"[INFO] Replacing original merged file. Backup -> {bak}")
        merged_path.replace(bak)
        out_path.replace(merged_path)
        print("[INFO] Replacement complete.")

if __name__ == "__main__":
    main()
