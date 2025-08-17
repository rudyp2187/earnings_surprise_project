#!/usr/bin/env python3
"""
scripts/backtest_from_predictions.py
Simple backtest that uses an existing predictions CSV (with p_hat or p_hat_calibrated)
and price table to simulate selecting top_k per earnings day and holding for hold_days.

Outputs:
 - output/bt_trades_from_preds.csv
 - output/bt_daily_from_preds.csv
Usage:
  python3 scripts/backtest_from_predictions.py --predictions output/final_predictions_calibrated.csv --prices output/prices.csv
"""
import argparse, os, sys
import pandas as pd, numpy as np

def load_prices(path):
    p = pd.read_csv(path, index_col=0, parse_dates=True, low_memory=False)
    p.index = pd.to_datetime(p.index, utc=True, errors='coerce')
    return p

def build_trades(preds, prices, pcol, top_k, hold_days):
    ticker_col = next((c for c in ("ticker","ticker_x","ticker_y") if c in preds.columns), None)
    preds = preds.copy()
    preds["earnings_date"] = pd.to_datetime(preds["earnings_date"], utc=True, errors='coerce')
    preds = preds.dropna(subset=["earnings_date"])
    preds["ticker"] = preds[ticker_col].astype(str).str.upper()
    price_min = prices.index.min()
    preds = preds[preds["earnings_date"] >= price_min]
    trades = []
    cols = set(map(str, prices.columns))
    for ed, g in preds.groupby("earnings_date"):
        top = g.sort_values(pcol, ascending=False).head(top_k)
        for _, r in top.iterrows():
            t = r["ticker"]
            if t not in cols: continue
            idx = prices.index.searchsorted(ed)
            if idx >= len(prices.index): continue
            entry_idx = int(idx); exit_idx = entry_idx + hold_days
            if exit_idx >= len(prices.index): continue
            p_entry = prices.iloc[entry_idx].get(t, np.nan)
            p_exit = prices.iloc[exit_idx].get(t, np.nan)
            if pd.isna(p_entry) or pd.isna(p_exit): continue
            ret = (p_exit / p_entry) - 1.0
            trades.append({"date": prices.index[entry_idx], "ticker": t, "earnings_date": ed,
                           "p_hat": float(r.get(pcol, r.get("p_hat", np.nan))),
                           "ret_fwd": float(ret)})
    trades = pd.DataFrame(trades).sort_values(["date","p_hat"], ascending=[True, False]).reset_index(drop=True)
    return trades

def daily_from_trades(trades):
    if trades.empty:
        return pd.DataFrame(columns=["date","n_trades","avg_ret","cum_ret"])
    df = trades.groupby("date")["ret_fwd"].agg(["count","mean"]).reset_index().rename(columns={"count":"n_trades","mean":"avg_ret"})
    df = df.sort_values("date")
    df["cum_ret"] = (1 + df["avg_ret"]).cumprod() - 1
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--outdir", default="output")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--hold_days", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    preds = pd.read_csv(args.predictions, low_memory=False)
    prices = load_prices(args.prices)
    pcol = next((c for c in ("p_hat_calibrated","p_hat","p_hat_cal") if c in preds.columns), None)
    if pcol is None:
        print("[ERROR] No p_hat column in predictions"); sys.exit(1)

    trades = build_trades(preds, prices, pcol, args.top_k, args.hold_days)
    trades.to_csv(os.path.join(args.outdir, "bt_trades_from_preds.csv"), index=False)
    daily = daily_from_trades(trades)
    daily.to_csv(os.path.join(args.outdir, "bt_daily_from_preds.csv"), index=False)
    print(f"[INFO] Saved trades -> {os.path.join(args.outdir,'bt_trades_from_preds.csv')} (rows={len(trades)})")
    print(f"[INFO] Saved daily -> {os.path.join(args.outdir,'bt_daily_from_preds.csv')} (rows={len(daily)})")

if __name__ == "__main__":
    main()
