#!/usr/bin/env python3
"""
scripts/train_and_backtest.py

Train a final classifier on merged data (point-in-time features) and run a
simple event study / small holdout evaluation.

Usage example:
python3 scripts/train_and_backtest.py --merged output/merged_panel_clean.csv --prices output/prices.csv --outdir output --n_estimators 50 --max_depth 4 --learning_rate 0.1
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# model imports
try:
    from xgboost import XGBClassifier
    _USE_XGB = True
except Exception:
    from sklearn.ensemble import RandomForestClassifier
    _USE_XGB = False
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss

DATE_CANDIDATES = ["earnings_date", "fiscalDateEnding", "date", "price_date", "priceDate", "reportDate"]

def clean_dates_df(df: pd.DataFrame):
    for c in DATE_CANDIDATES:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", utc=True)
    return df

def infer_label(df: pd.DataFrame):
    if "beat" in df.columns:
        return df["beat"].astype(int)
    if "reportedEPS" in df.columns and "estimatedEPS" in df.columns:
        return (df["reportedEPS"] >= df["estimatedEPS"]).astype(int)
    if "surprise" in df.columns:
        return (df["surprise"] > 0).astype(int)
    if "EPS" in df.columns and "prev_EPS" in df.columns:
        return (df["EPS"] > df["prev_EPS"]).astype(int)
    raise ValueError("Cannot infer label.")

def prepare_features(df: pd.DataFrame, prices: pd.DataFrame):
    # Very lightweight features: previous EPS & surprise, price-based returns & vol
    df = df.copy()
    # ensure earnings_date parsed
    if "earnings_date" not in df.columns and "fiscalDateEnding" in df.columns:
        df = df.rename(columns={"fiscalDateEnding": "earnings_date"})
    df["earnings_date"] = pd.to_datetime(df["earnings_date"], errors="coerce", utc=True)

    # simple price-based features: last price and previous 1/5/20-day returns if possible
    price_cols = [c for c in prices.columns]
    # compute vol & returns per event
    def get_price_series(ticker):
        if ticker in prices.columns:
            s = prices[ticker].dropna()
            return s
        return None

    rows = []
    for _, r in df.iterrows():
        out = r.to_dict()
        t = r.get("ticker") or r.get("symbol") or r.get("ticker_x") or r.get("ticker_y")
        ed = r["earnings_date"]
        if t is None or pd.isna(ed):
            out["ret_1d_prev"] = np.nan
            out["ret_5d_prev"] = np.nan
            out["ret_20d_prev"] = np.nan
            out["vol_20d"] = np.nan
            rows.append(out); continue
        s = get_price_series(t)
        if s is None or s.empty:
            out["ret_1d_prev"] = np.nan
            out["ret_5d_prev"] = np.nan
            out["ret_20d_prev"] = np.nan
            out["vol_20d"] = np.nan
            rows.append(out); continue
        pos = s.index.searchsorted(ed)
        if pos == 0:
            out["ret_1d_prev"]=np.nan; out["ret_5d_prev"]=np.nan; out["ret_20d_prev"]=np.nan; out["vol_20d"]=np.nan
            rows.append(out); continue
        p_at = float(s.iloc[pos-1])
        for d in [1,5,20]:
            ref = pos - d
            if ref < 0:
                out[f"ret_{d}d_prev"] = np.nan
            else:
                p_ref = float(s.iloc[ref])
                out[f"ret_{d}d_prev"] = (p_at / p_ref) - 1.0 if (p_ref and not np.isnan(p_ref)) else np.nan
        # vol_20d
        start = max(0, pos-21)
        window = s.iloc[start:pos]
        if len(window) >= 2:
            ret = window.pct_change().dropna()
            out["vol_20d"] = float(ret.std() * np.sqrt(252)) if not ret.empty else np.nan
        else:
            out["vol_20d"] = np.nan
        rows.append(out)
    df2 = pd.DataFrame(rows)
    return df2

def train_and_evaluate(merged, prices, outdir, n_estimators=50, max_depth=4, learning_rate=0.1):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    # normalize ticker column
    for col in ["ticker","symbol","ticker_x","ticker_y"]:
        if col in merged.columns:
            if col != "ticker":
                merged = merged.rename(columns={col: "ticker"})
            break

    merged = clean_dates_df(merged)
    prices.index = pd.to_datetime(prices.index, errors="coerce", utc=True)
    prices = prices.sort_index()

    df = prepare_features(merged, prices)

    # choose feature columns
    feature_candidates = ["prev_EPS","prev_surprise","EPS","surprise","ret_1d_prev","ret_5d_prev","ret_20d_prev","vol_20d"]
    features = [c for c in feature_candidates if c in df.columns]
    X = df[features].fillna(0.0)
    y = infer_label(df)

    # train/test split by time to avoid leakage (last 20% as test by dates)
    df = df.assign(label=y).sort_values("earnings_date")
    cutoff_idx = int(len(df) * 0.8)
    train_df = df.iloc[:cutoff_idx]
    test_df = df.iloc[cutoff_idx:]

    X_train = train_df[features].fillna(0.0)
    y_train = train_df["label"]
    X_test = test_df[features].fillna(0.0)
    y_test = test_df["label"]

    if _USE_XGB:
        model = XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                              n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate)
    else:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1)

    model.fit(X_train, y_train)

    # predict
    try:
        p_hat = model.predict_proba(X_test)[:,1]
    except Exception:
        p_hat = model.predict(X_test)

    preds = X_test.copy()
    preds["label"] = y_test.values
    preds["p_hat"] = p_hat
    preds_out = Path(outdir) / "predictions_test.csv"
    preds.to_csv(preds_out, index=False)
    print(f"[INFO] saved predictions -> {preds_out}")

    # metrics
    y_pred = (p_hat >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, p_hat) if len(np.unique(y_test))>1 else np.nan,
        "log_loss": log_loss(y_test, p_hat, labels=[0,1]) if len(np.unique(y_test))>1 else np.nan
    }
    print("[INFO] MODEL METRICS (final):")
    for k,v in metrics.items():
        print(f" - {k}: {v}")

    # save model
    try:
        import joblib
        model_path = Path(outdir)/"final_classifier.joblib"
        joblib.dump(model, model_path)
        print(f"[INFO] model saved to {model_path}")
    except Exception as e:
        print("[WARN] Could not save model:", e)

    return model, features, metrics

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merged", required=True)
    p.add_argument("--prices", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--n_estimators", type=int, default=50)
    p.add_argument("--max_depth", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=0.1)
    args = p.parse_args()

    merged = pd.read_csv(args.merged, low_memory=False)
    prices = pd.read_csv(args.prices, index_col=0)

    merged = clean_dates_df(merged)
    prices.index = pd.to_datetime(prices.index, errors="coerce", utc=True)
    prices = prices.sort_index()

    model, features, metrics = train_and_evaluate(merged, prices, args.outdir,
                                                 n_estimators=args.n_estimators,
                                                 max_depth=args.max_depth,
                                                 learning_rate=args.learning_rate)
    # quick event-study on top-decile of predictions across test set
    print("[INFO] Quick event study (top-decile forward returns) ...")
    # load preds
    preds = pd.read_csv(Path(args.outdir)/"predictions_test.csv")
    # ensure predictions have earnings_date & ticker in merged test slice
    # attempt simplistic match using index alignment: the preds rows correspond to test_df in order.
    # best-effort only: map preds back to test_df earnings_date/ticker if present:
    try:
        df = merged.sort_values("earnings_date").reset_index(drop=True)
        cutoff = int(len(df) * 0.8)
        test_df = df.iloc[cutoff:].reset_index(drop=True)
        preds = pd.concat([test_df.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
    except Exception:
        pass

    # compute forward returns for preds top-decile
    def fwd3(row):
        t = row.get("ticker") or row.get("symbol")
        ed = row.get("earnings_date")
        if pd.isna(ed) or t not in prices.columns:
            return np.nan
        ed = pd.to_datetime(ed, errors="coerce", utc=True)
        return get_price_forward_return(prices, t, ed, 3)

    def get_price_forward_return(prices, ticker, ed, days):
        # very similar helper as in backtest script
        s = prices[ticker].dropna()
        if s.empty:
            return np.nan
        pos = s.index.searchsorted(ed)
        if pos == 0:
            return np.nan
        start = pos-1
        target = start + days
        if target >= len(s):
            return np.nan
        return float(s.iloc[target]) / float(s.iloc[start]) - 1.0

    preds["earnings_date"] = pd.to_datetime(preds["earnings_date"], errors="coerce", utc=True)
    preds["fwd3"] = preds.apply(lambda r: fwd3(r), axis=1)
    preds = preds.dropna(subset=["fwd3"])
    if preds.empty:
        print("[WARN] no forward returns computable for preds.")
        return

    # top decile
    cutoff = np.nanpercentile(preds["p_hat"], 90)
    top = preds[preds["p_hat"] >= cutoff]
    if top.empty:
        print("[WARN] top-decile empty.")
    else:
        avg = top["fwd3"].mean()
        print(f"[INFO] Top-decile avg forward-3d return: {avg:.6%} (n={len(top)})")
    print("[INFO] Done.")

if __name__ == "__main__":
    main()
