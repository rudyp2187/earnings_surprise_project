#!/usr/bin/env python3
"""
scripts/report.py
Produce a concise report from model predictions + prices:
 - top-decile event study + t-test
 - decile forward-return summary
 - equity curve (avg per-event)
 - saves outputs to output/
Usage:
  python3 scripts/report.py --predictions output/final_predictions_calibrated.csv --prices output/prices.csv
"""
import argparse, os, sys
import pandas as pd, numpy as np
from scipy import stats
import matplotlib.pyplot as plt

def load_prices(path):
    p = pd.read_csv(path, index_col=0, parse_dates=True, low_memory=False)
    p.index = pd.to_datetime(p.index, utc=True, errors='coerce')
    return p

def build_trades(preds, prices, pcol="p_hat_calibrated", top_k=10, hold_days=3):
    # normalize column names
    ticker_col = next((c for c in ("ticker","ticker_x","ticker_y") if c in preds.columns), None)
    if ticker_col is None:
        raise ValueError("No ticker column found in predictions")
    preds = preds.copy()
    preds["earnings_date"] = pd.to_datetime(preds["earnings_date"], utc=True, errors='coerce')
    preds = preds.dropna(subset=["earnings_date"])
    preds["ticker"] = preds[ticker_col].astype(str).str.upper()
    # price coverage filter
    price_min = prices.index.min()
    preds = preds[preds["earnings_date"] >= price_min]
    trades = []
    cols = set(map(str, prices.columns))
    for ed, g in preds.groupby("earnings_date"):
        top = g.sort_values(pcol, ascending=False).head(top_k)
        for _, r in top.iterrows():
            t = r["ticker"]
            if t not in cols: 
                continue
            idx = prices.index.searchsorted(ed)
            if idx >= len(prices.index): 
                continue
            entry_idx = int(idx)
            exit_idx = entry_idx + hold_days
            if exit_idx >= len(prices.index):
                continue
            p_entry = prices.iloc[entry_idx].get(t, np.nan)
            p_exit = prices.iloc[exit_idx].get(t, np.nan)
            if pd.isna(p_entry) or pd.isna(p_exit):
                continue
            ret = (p_exit / p_entry) - 1.0
            trades.append({
                "date": prices.index[entry_idx],
                "ticker": t,
                "earnings_date": ed,
                "p_hat": float(r.get(pcol, r.get("p_hat", np.nan))),
                "price_entry": float(p_entry),
                "price_exit": float(p_exit),
                "ret_fwd": float(ret)
            })
    trades = pd.DataFrame(trades).sort_values(["date","p_hat"], ascending=[True, False]).reset_index(drop=True)
    return trades

def decile_summary(trades, pcol="p_hat"):
    if trades.empty:
        return pd.DataFrame()
    trades = trades.copy()
    trades["decile"] = pd.qcut(trades[pcol], 10, labels=False, duplicates="drop") + 1
    agg = trades.groupby("decile")["ret_fwd"].agg(["count","mean","std"]).sort_index(ascending=False)
    return agg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--outdir", default="output")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--hold_days", type=int, default=3)
    ap.add_argument("--pcol", default=None)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    preds = pd.read_csv(args.predictions, low_memory=False)
    prices = load_prices(args.prices)

    pcol = args.pcol or next((c for c in ("p_hat_calibrated","p_hat","p_hat_cal") if c in preds.columns), None)
    if pcol is None:
        print("[ERROR] no p_hat column found in predictions", preds.columns.tolist())
        sys.exit(1)

    trades = build_trades(preds, prices, pcol=pcol, top_k=args.top_k, hold_days=args.hold_days)
    trades.to_csv(os.path.join(args.outdir, "top_decile_events.csv"), index=False)
    print(f"[INFO] Saved trades -> {os.path.join(args.outdir, 'top_decile_events.csv')} rows={len(trades)}")

    # top-decile overall test
    if len(trades) > 0:
        cutoff = max(1, int(len(trades) * 0.1))
        topd = trades.nlargest(cutoff, "p_hat")
        mean_ret = topd["ret_fwd"].mean()
        std_ret = topd["ret_fwd"].std(ddof=1)
        tstat, pval = stats.ttest_1samp(topd["ret_fwd"], 0.0)
        print("Top-decile (n={}): mean_ret={:.4%}, std={:.4%}, t={:.3f}, p={:.4f}".format(len(topd), mean_ret, std_ret, tstat, pval))
        print("Top sample:")
        print(topd.head(10).to_string(index=False))

    # decile table
    deciles = decile_summary(trades, pcol="p_hat")
    deciles.to_csv(os.path.join(args.outdir, "decile_summary.csv"))
    print("[INFO] Saved decile summary -> decile_summary.csv")

    # equity curve
    if not trades.empty:
        daily = trades.groupby("date")["ret_fwd"].mean().reset_index().sort_values("date")
        daily["cum"] = (1 + daily["ret_fwd"]).cumprod() - 1
        fig, ax = plt.subplots(figsize=(10,5))
        ax.plot(daily["date"], daily["cum"], label="cum returns (avg per event)")
        ax.set_title("Equity curve (avg per-event)")
        ax.set_xlabel("Date"); ax.set_ylabel("Cumulative return")
        ax.grid(True); ax.legend()
        fig.tight_layout()
        out_png = os.path.join(args.outdir, "equity_curve.png")
        fig.savefig(out_png)
        print(f"[INFO] Saved equity curve -> {out_png}")

    # save overall summary.csv
    summary = {
        "n_trades": len(trades),
        "top_decile_mean": float(mean_ret) if len(trades)>0 else None,
        "top_decile_std": float(std_ret) if len(trades)>0 else None
    }
    pd.DataFrame([summary]).to_csv(os.path.join(args.outdir, "report_summary.csv"), index=False)
    print("[INFO] Saved summary -> report_summary.csv")

if __name__ == "__main__":
    main()
