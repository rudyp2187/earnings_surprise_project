#!/usr/bin/env python3
"""
scripts/backtest_strategy.py

Rolling backtest driver that trains a model on prior events and forms trades
on test days. This variant is defensive against single-class training labels
and handles timestamp comparisons robustly.
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# Use XGBoost if present
try:
    from xgboost import XGBClassifier
    _USE_XGB = True
except Exception:
    from sklearn.ensemble import RandomForestClassifier
    _USE_XGB = False

def find_merged_file(path: str):
    p = Path(path)
    if p.exists():
        return p
    alt = Path("output/merged_panel.csv")
    if alt.exists():
        return alt
    raise FileNotFoundError(f"No merged panel found at {path} or output/merged_panel.csv")

def clean_dates(df: pd.DataFrame):
    for c in ["earnings_date", "fiscalDateEnding", "date", "price_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)
    return df

def get_price_on_or_before(prices, ticker, dt):
    if ticker not in prices.columns:
        return np.nan, None
    s = prices[ticker].dropna()
    if s.empty:
        return np.nan, None
    idx = s.index.searchsorted(dt)
    if idx == 0:
        return np.nan, None
    pos = idx - 1
    return float(s.iloc[pos]), s.index[pos]

def get_price_after_n_trading_days(prices, ticker, dt, n):
    if ticker not in prices.columns:
        return np.nan, None
    s = prices[ticker].dropna()
    if s.empty:
        return np.nan, None
    idx = s.index.searchsorted(dt)
    if idx == 0:
        return np.nan, None
    start_pos = idx - 1
    target = start_pos + n
    if target >= len(s) or target < 0:
        return np.nan, None
    return float(s.iloc[target]), s.index[target]

def build_point_in_time_features(events: pd.DataFrame, prices: pd.DataFrame):
    rows = []
    for _, r in events.iterrows():
        t = r.get("ticker") or r.get("symbol") or r.get("ticker_x") or r.get("ticker_y")
        ed = r.get("earnings_date")
        out = dict(r)
        out["ticker"] = t
        out["earnings_date"] = pd.to_datetime(ed, errors="coerce", utc=True)
        if pd.isna(out["earnings_date"]) or t is None:
            out.update({"price_at": np.nan, "ret_1d_prev": np.nan, "ret_5d_prev": np.nan, "ret_20d_prev": np.nan, "vol_20d": np.nan})
            rows.append(out); continue
        p_at, p_date = get_price_on_or_before(prices, t, out["earnings_date"])
        out["price_at"] = p_at
        out["price_date"] = p_date
        if t in prices.columns:
            s = prices[t].dropna()
            pos = s.index.searchsorted(out["earnings_date"])
            if pos == 0:
                out["ret_1d_prev"] = out["ret_5d_prev"] = out["ret_20d_prev"] = np.nan
            else:
                pval = float(s.iloc[pos-1])
                for d in [1,5,20]:
                    ref = pos - d
                    if ref < 0:
                        out[f"ret_{d}d_prev"] = np.nan
                    else:
                        pref = float(s.iloc[ref])
                        out[f"ret_{d}d_prev"] = (pval / pref - 1.0) if (pref and not np.isnan(pref)) else np.nan
                start = max(0, pos-21)
                window = s.iloc[start:pos]
                if len(window) >= 2:
                    rts = window.pct_change().dropna()
                    out["vol_20d"] = float(rts.std() * (252 ** 0.5)) if not rts.empty else np.nan
                else:
                    out["vol_20d"] = np.nan
        else:
            out["ret_1d_prev"] = out["ret_5d_prev"] = out["ret_20d_prev"] = np.nan
            out["vol_20d"] = np.nan
        rows.append(out)
    return pd.DataFrame(rows)

def infer_label(df: pd.DataFrame):
    if "beat" in df.columns:
        return df["beat"].astype(int)
    if "reportedEPS" in df.columns and "estimatedEPS" in df.columns:
        return (df["reportedEPS"] >= df["estimatedEPS"]).astype(int)
    if "surprise" in df.columns:
        return (df["surprise"] > 0).astype(int)
    if "EPS" in df.columns and "prev_EPS" in df.columns:
        return (df["EPS"] > df["prev_EPS"]).astype(int)
    raise ValueError("Cannot infer label column from merged data.")

def prepare_Xy(df: pd.DataFrame, feature_candidates=None):
    if feature_candidates is None:
        feature_candidates = ["prev_EPS","prev_surprise","EPS","surprise","ret_1d_prev","ret_5d_prev","ret_20d_prev","vol_20d"]
    features = [c for c in feature_candidates if c in df.columns]
    X = df[features].fillna(0.0)
    y = infer_label(df)
    return X, y, features

def train_model(X, y, n_estimators=50, max_depth=4, learning_rate=0.1):
    if _USE_XGB:
        model = XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                              n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
    else:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1)
    model.fit(X, y)
    return model

def compute_forward_return(prices, ticker, ed, hold_days):
    p0, _ = get_price_on_or_before(prices, ticker, ed)
    p1, _ = get_price_after_n_trading_days(prices, ticker, ed, hold_days)
    if np.isnan(p0) or np.isnan(p1):
        return np.nan
    return (p1 / p0) - 1.0

def rolling_backtest(merged, prices, outdir, hold_days=3, top_k=10, min_train=200,
                     start=None, end=None, n_estimators=50, max_depth=4, learning_rate=0.1):

    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)

    # normalize columns
    tcol = None
    for c in ["ticker","symbol","ticker_x","ticker_y"]:
        if c in merged.columns:
            tcol = c; break
    if tcol and tcol != "ticker":
        merged = merged.rename(columns={tcol: "ticker"})
    if "earnings_date" not in merged.columns and "fiscalDateEnding" in merged.columns:
        merged = merged.rename(columns={"fiscalDateEnding": "earnings_date"})
    merged = clean_dates(merged)

    if start:
        merged = merged[merged["earnings_date"] >= pd.to_datetime(start, errors="coerce", utc=True)]
    if end:
        merged = merged[merged["earnings_date"] <= pd.to_datetime(end, errors="coerce", utc=True)]

    price_max = prices.index.max()
    cutoff = price_max - pd.Timedelta(days=hold_days)
    before = len(merged)
    merged = merged[merged["earnings_date"] <= cutoff]
    after = len(merged)
    print(f"[INFO] price_max={price_max}, hold_days={hold_days}, cutoff={cutoff}")
    print(f"[INFO] merged events before/after price cutoff: {before}/{after}")

    if merged.empty:
        print("[ERROR] No merged events within price coverage. Exiting.")
        return pd.DataFrame(), pd.DataFrame()

    merged = merged.sort_values("earnings_date").reset_index(drop=True)
    total = len(merged)
    print(f"[INFO] Events available for backtest after filtering: {total}")

    effective_min_train = min_train
    if total <= min_train:
        effective_min_train = max(5, int(total * 0.2))
        print(f"[WARN] min_train ({min_train}) > available events ({total}). Auto-relaxing min_train -> {effective_min_train}")

    unique_days = sorted(merged["earnings_date"].dropna().unique())
    trades = []
    daily = []

    for d in unique_days:
        prior = merged[merged["earnings_date"] < d]
        if len(prior) < effective_min_train:
            continue
        test_events = merged[merged["earnings_date"] == d]
        if test_events.empty:
            continue

        prior_feats = build_point_in_time_features(prior, prices)
        test_feats = build_point_in_time_features(test_events, prices)

        X_train, y_train, feature_cols = prepare_Xy(prior_feats)
        X_test = test_feats[feature_cols].copy().fillna(0.0)

        if X_train.shape[0] < 2 or X_test.shape[0] == 0:
            continue

        # handle single-class training set
        if pd.Series(y_train).nunique() < 2:
            const_prob = float(np.mean(y_train))
            print(f"[WARN] Training labels for date {d.date()} contain single class -> using constant p_hat={const_prob:.4f}")
            p = np.full(len(X_test), const_prob, dtype=float)
        else:
            model = train_model(X_train, y_train, n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
            try:
                p = model.predict_proba(X_test)[:, 1]
            except Exception:
                p = model.predict(X_test).astype(float)

        test_feats = test_feats.reset_index(drop=True)
        test_feats["p_hat"] = p
        # compute benchmark (mean forward return among test tickers)
        bench_vals = []
        for _, s in test_feats.iterrows():
            rr = compute_forward_return(prices, s["ticker"], s["earnings_date"], hold_days)
            if not np.isnan(rr):
                bench_vals.append(rr)
        benchmark = np.mean(bench_vals) if bench_vals else np.nan

        topk = test_feats.sort_values("p_hat", ascending=False).head(top_k)
        for _, r in topk.iterrows():
            t = r["ticker"]
            ret_fwd = compute_forward_return(prices, t, r["earnings_date"], hold_days)
            alpha = (ret_fwd - benchmark) if (not np.isnan(ret_fwd) and not np.isnan(benchmark)) else np.nan
            trades.append({
                "date": pd.to_datetime(r["earnings_date"], errors="coerce", utc=True),
                "ticker": t,
                "p_hat": float(r["p_hat"]),
                "ret_fwd": ret_fwd,
                "benchmark": benchmark,
                "alpha": alpha
            })

    # build daily summary by grouping trades (robust timestamp handling)
    if trades:
        trades_df = pd.DataFrame(trades)
        daily_df = trades_df.groupby("date").agg(
            n_trades=("ticker", "count"),
            avg_ret=("ret_fwd", "mean"),
            avg_bench=("benchmark", "mean"),
            avg_alpha=("alpha", "mean")
        ).reset_index().sort_values("date").reset_index(drop=True)
    else:
        trades_df = pd.DataFrame(columns=["date", "ticker", "p_hat", "ret_fwd", "benchmark", "alpha"])
        daily_df = pd.DataFrame(columns=["date", "n_trades", "avg_ret", "avg_bench", "avg_alpha"])

    out_trades = Path(outdir) / "bt_trades.csv"
    out_daily = Path(outdir) / "bt_daily.csv"
    trades_df.to_csv(out_trades, index=False)
    daily_df.to_csv(out_daily, index=False)
    print(f"[INFO] Saved trades -> {out_trades} (rows={len(trades_df)})")
    print(f"[INFO] Saved daily -> {out_daily} (rows={len(daily_df)})")
    if trades_df.empty:
        print("[WARN] No trades generated (trades list empty). Try lowering --min_train, expanding merged panel, or ensuring merged events fall within price coverage.")
    return trades_df, daily_df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merged", default="output/merged_panel.csv")
    p.add_argument("--prices", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--hold_days", type=int, default=3)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--min_train", type=int, default=200)
    p.add_argument("--start", type=str, default=None)
    p.add_argument("--end", type=str, default=None)
    p.add_argument("--n_estimators", type=int, default=50)
    p.add_argument("--max_depth", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=0.1)
    args = p.parse_args()

    merged_file = find_merged_file(args.merged)
    print(f"[INFO] Using merged panel file: {merged_file}")
    merged = pd.read_csv(merged_file, low_memory=False)
    merged = clean_dates(merged)

    prices = pd.read_csv(args.prices, index_col=0)
    prices.index = pd.to_datetime(prices.index, errors="coerce", utc=True)
    prices = prices.sort_index()
    print(f"[INFO] Prices index range: {prices.index.min()} -> {prices.index.max()}")

    rolling_backtest(merged=merged, prices=prices, outdir=args.outdir,
                     hold_days=args.hold_days, top_k=args.top_k, min_train=args.min_train,
                     start=args.start, end=args.end, n_estimators=args.n_estimators,
                     max_depth=args.max_depth, learning_rate=args.learning_rate)

if __name__ == "__main__":
    main()
