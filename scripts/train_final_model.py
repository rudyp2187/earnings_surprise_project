#!/usr/bin/env python3
# scripts/train_final_model.py
"""
Train final model with tuned hyperparameters, save model & predictions,
print metrics, feature importances, and run a simple event study (3-day forward).
"""

import os, joblib, argparse
import numpy as np
import pandas as pd
from datetime import timedelta
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, log_loss

# try XGBoost first, fall back to RandomForest
try:
    from xgboost import XGBClassifier
    _USE_XGB = True
except Exception:
    from sklearn.ensemble import RandomForestClassifier
    _USE_XGB = False

from sklearn.ensemble import RandomForestClassifier

# timezone-safe helpers (same idea used earlier)
def _series_to_naive(series: pd.Series) -> pd.Series:
    s = series.copy()
    idx = pd.to_datetime(s.index, errors="coerce")
    try:
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
    except Exception:
        try:
            idx = idx.tz_localize(None)
        except Exception:
            pass
    s.index = idx
    return s

def _ts_to_naive(ts):
    t = pd.to_datetime(ts, errors="coerce")
    if pd.isna(t):
        return pd.NaT
    try:
        if getattr(t, "tz", None) is not None:
            t = t.tz_convert("UTC").tz_localize(None)
    except Exception:
        try:
            t = t.tz_localize(None)
        except Exception:
            pass
    return pd.Timestamp(t)

def _last_pre_date_idx(series: pd.Series, dt):
    if series is None or series.empty:
        return None
    s = _series_to_naive(series)
    dt_pre = _ts_to_naive(pd.to_datetime(dt) - timedelta(days=1))
    if pd.isna(dt_pre):
        return None
    pos = s.index.searchsorted(dt_pre)
    if pos == len(s.index):
        pos = len(s.index)-1
    if s.index[pos] > dt_pre and pos > 0:
        pos = pos - 1
    return int(pos)

def prev_return(prices: pd.DataFrame, ticker: str, as_of: pd.Timestamp, days: int):
    if ticker not in prices.columns:
        return 0.0
    series = prices[ticker]
    ia = _last_pre_date_idx(series, as_of)
    if ia is None or ia <= 0:
        return 0.0
    ip = max(0, ia - days)
    s = _series_to_naive(series).ffill().bfill()
    p_asof = s.iloc[ia]
    p_prev = s.iloc[ip]
    if p_prev == 0 or pd.isna(p_asof) or pd.isna(p_prev):
        return 0.0
    return float(p_asof / p_prev - 1.0)

def forward_return(prices: pd.DataFrame, ticker: str, as_of: pd.Timestamp, horizon_days: int):
    if ticker not in prices.columns:
        return None
    series = prices[ticker]
    ia = _last_pre_date_idx(series, as_of + timedelta(days=1))  # start next trading day
    if ia is None:
        return None
    idx_target = min(len(series.index)-1, ia + horizon_days)
    s = _series_to_naive(series).ffill().bfill()
    p0 = s.iloc[ia]
    p1 = s.iloc[idx_target]
    if p0 == 0 or pd.isna(p0) or pd.isna(p1):
        return None
    return float(p1 / p0 - 1.0)

def engineer_features_no_leak(merged, prices):
    df = merged.copy()
    # canonical earnings date
    if "earnings_date" not in df.columns:
        if "fiscalDateEnding" in df.columns:
            df["earnings_date"] = pd.to_datetime(df["fiscalDateEnding"], errors="coerce")
        else:
            raise ValueError("No earnings_date column found")
    else:
        df["earnings_date"] = pd.to_datetime(df["earnings_date"], errors="coerce")
    df = df.dropna(subset=["earnings_date"]).reset_index(drop=True)

    # derive label
    if "surprise" in df.columns:
        df["beat"] = (df["surprise"] > 0).astype(int)
    else:
        df["beat"] = ((df.get("EPS", 0) - df.get("prev_EPS", 0)) > 0).astype(int)

    # infer ticker
    if "ticker" not in df.columns:
        if "ticker_x" in df.columns:
            df["ticker"] = df["ticker_x"].astype(str)
        elif "ticker_y" in df.columns:
            df["ticker"] = df["ticker_y"].astype(str)
        else:
            raise ValueError("Cannot find ticker column")

    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index, errors="coerce")
    returns = prices.pct_change().fillna(0)
    vol_map = {t: returns[t].rolling(20, min_periods=1).std() for t in prices.columns}

    for d in (1,5,20):
        df[f"ret_{d}d_prev"] = 0.0
    df["vol_20d"] = 0.0

    for i, r in df.iterrows():
        t = str(r["ticker"])
        if t not in prices.columns: 
            continue
        s = prices[t].ffill().bfill()
        ia = _last_pre_date_idx(s, r["earnings_date"])
        if ia is None:
            continue
        for d in (1,5,20):
            ip = max(0, ia - d)
            try:
                df.at[i, f"ret_{d}d_prev"] = float(s.iloc[ia]/s.iloc[ip]-1.0)
            except Exception:
                df.at[i, f"ret_{d}d_prev"] = 0.0
        try:
            v = vol_map[t].iloc[ia]
            df.at[i, "vol_20d"] = float(v) if not pd.isna(v) else 0.0
        except Exception:
            df.at[i, "vol_20d"] = 0.0

    if "prev_EPS" not in df.columns: df["prev_EPS"]=0.0
    if "prev_surprise" not in df.columns: df["prev_surprise"]=0.0
    df["surprise_pct_prev"] = df.apply(lambda r: (abs(r["prev_surprise"])/abs(r["prev_EPS"])) if (r["prev_EPS"] not in (0, None, np.nan)) else 0.0, axis=1)

    feature_cols = ["prev_EPS","prev_surprise","surprise_pct_prev","ret_1d_prev","ret_5d_prev","ret_20d_prev","vol_20d"]
    df[feature_cols] = df[feature_cols].fillna(0.0)

    # filter to tickers that exist in prices
    df = df[df["ticker"].isin(prices.columns)].copy()
    return df, feature_cols

def train_and_save(merged_path, prices_path, outdir, params):
    os.makedirs(outdir, exist_ok=True)
    prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)
    prices.columns = prices.columns.astype(str)
    merged = pd.read_csv(merged_path)
    # ensure 'earnings_date' exists (some earlier scripts saved fiscalDateEnding)
    if "earnings_date" not in merged.columns and "fiscalDateEnding" in merged.columns:
        merged["earnings_date"] = merged["fiscalDateEnding"]

    df, feature_cols = engineer_features_no_leak(merged, prices)
    if df.empty:
        raise RuntimeError("No events after filtering")

    # time-based split
    df = df.sort_values("earnings_date").reset_index(drop=True)
    n = len(df)
    n_test = max(1, int(np.ceil(n * 0.3)))
    train = df.iloc[:-n_test] if n_test < n else df.iloc[:1]
    test = df.iloc[-n_test:] if n_test <= n else df.iloc[-1:]

    X_train = train[feature_cols].values
    y_train = train["beat"].values
    X_test = test[feature_cols].values
    y_test = test["beat"].values

    if _USE_XGB:
        model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", **params)
    else:
        model = RandomForestClassifier(random_state=42, **params)

    model.fit(X_train, y_train)
    if hasattr(model, "predict_proba"):
        p_test = model.predict_proba(X_test)[:,1]
    else:
        p_test = model.predict(X_test)

    y_pred = (p_test >= 0.5).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, p_test) if len(np.unique(y_test))>1 else None,
        "log_loss": log_loss(y_test, p_test) if (p_test.min()>=0 and p_test.max()<=1) else None
    }

    # save model & preds
    model_path = os.path.join(outdir, "final_classifier.joblib")
    joblib.dump(model, model_path)
    preds = test.copy().reset_index(drop=True)
    preds["p_hat"] = p_test
    preds.to_csv(os.path.join(outdir, "final_predictions.csv"), index=False)

    # feature importances
    fi = None
    try:
        if hasattr(model, "feature_importances_"):
            fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    except Exception:
        fi = None

    # event study top-decile 3-day forward
    cutoff = np.nanpercentile(p_test, 90)
    top = preds[preds["p_hat"] >= cutoff]
    ev_rets = []
    for _, r in top.iterrows():
        fr = forward_return(prices, r["ticker"], pd.to_datetime(r["earnings_date"]), 3)
        if fr is not None:
            ev_rets.append(fr)
    ev_avg = float(np.nanmean(ev_rets)) if ev_rets else None

    # print results
    print("MODEL METRICS (final):")
    for k,v in metrics.items():
        print(f" - {k}: {v}")
    if fi is not None:
        print("\nTop feature importances:")
        print(fi.head(10).to_string())
    else:
        print("\nNo feature importances available for this model type.")

    if ev_avg is not None:
        print(f"\nEvent study: avg 3-day forward return for top-decile = {ev_avg:.4%} (n={len(ev_rets)})")
    else:
        print("\nEvent study: no forward returns available for top-decile")

    print(f"\nSaved model -> {model_path}")
    print(f"Saved predictions -> {os.path.join(outdir, 'final_predictions.csv')}")
    return metrics, model_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", default="output/merged_panel.csv")
    parser.add_argument("--prices", default="output/prices.csv")
    parser.add_argument("--outdir", default="output")
    parser.add_argument("--n_estimators", type=int, default=50)
    parser.add_argument("--max_depth", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    args = parser.parse_args()

    params = {}
    if _USE_XGB:
        params = {"n_estimators": args.n_estimators, "max_depth": args.max_depth, "learning_rate": args.learning_rate}
    else:
        params = {"n_estimators": args.n_estimators, "max_depth": args.max_depth}

    metrics, model_path = train_and_save(args.merged, args.prices, args.outdir, params)

if __name__ == "__main__":
    main()
