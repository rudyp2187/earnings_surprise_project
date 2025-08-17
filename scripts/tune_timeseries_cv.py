#!/usr/bin/env python3
# scripts/tune_timeseries_cv.py
"""
Time-series cross-validation + hyperparameter search for earnings surprise classifier.

- Uses XGBoost if available; otherwise scikit-learn RandomForest.
- Uses TimeSeriesSplit for temporally aware CV.
- Saves GridSearchCV result object to a joblib file for inspection.
"""

import os
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import roc_auc_score
from datetime import timedelta
import warnings

# try XGBoost
try:
    from xgboost import XGBClassifier
    USE_XGB = True
except Exception:
    from sklearn.ensemble import RandomForestClassifier
    USE_XGB = False

from sklearn.ensemble import RandomForestClassifier

# ---------------------------
# Timezone-robust helpers
# ---------------------------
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

def _ts_to_naive(ts) -> pd.Timestamp:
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
        pos = len(s.index) - 1
    if s.index[pos] > dt_pre and pos > 0:
        pos = pos - 1
    return int(pos)

# ---------------------------
# Data loading + features
# ---------------------------
def load_and_make_features(merged_path, prices_path, sample_limit=None):
    m = pd.read_csv(merged_path)
    prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)
    prices.columns = prices.columns.astype(str)

    # canonical earnings_date
    if "earnings_date" not in m.columns:
        if "fiscalDateEnding" in m.columns:
            m["earnings_date"] = pd.to_datetime(m["fiscalDateEnding"], errors="coerce")
        else:
            for c in m.columns:
                tmp = pd.to_datetime(m[c], errors="coerce")
                if tmp.notna().sum() > 0:
                    m["earnings_date"] = tmp
                    break
    else:
        m["earnings_date"] = pd.to_datetime(m["earnings_date"], errors="coerce")

    m = m.dropna(subset=["earnings_date"]).reset_index(drop=True)

    # target
    if "surprise" in m.columns:
        m["beat"] = (m["surprise"] > 0).astype(int)
    else:
        m["beat"] = ((m.get("EPS", 0) - m.get("prev_EPS", 0)) > 0).astype(int)

    # detect ticker column
    if "ticker" not in m.columns:
        if "ticker_x" in m.columns:
            m["ticker"] = m["ticker_x"].astype(str)
        elif "ticker_y" in m.columns:
            m["ticker"] = m["ticker_y"].astype(str)
        else:
            price_set = set(prices.columns)
            cand = None
            for c in m.columns:
                vals = m[c].dropna().astype(str).unique()
                inter = set(vals).intersection(price_set)
                if len(inter) >= max(1, min(5, int(0.1 * len(vals)))):
                    cand = c
                    break
            if cand is None:
                raise RuntimeError("Cannot identify ticker column in merged data.")
            m["ticker"] = m[cand].astype(str)

    # prepare prices (naive index)
    prices_naive = prices.copy()
    prices_naive.index = pd.to_datetime(prices_naive.index, errors="coerce")
    returns = prices_naive.pct_change().fillna(0)
    vol_map = {t: returns[t].rolling(20, min_periods=1).std() for t in prices_naive.columns}

    for d in (1,5,20):
        m[f"ret_{d}d_prev"] = 0.0
    m["vol_20d"] = 0.0

    # fill features per event
    for i, r in m.iterrows():
        t = str(r["ticker"])
        if t not in prices_naive.columns:
            continue
        s = prices_naive[t].ffill().bfill()
        ia = _last_pre_date_idx(s, r["earnings_date"])
        if ia is None:
            continue
        for d in (1,5,20):
            ip = max(0, ia - d)
            try:
                m.at[i, f"ret_{d}d_prev"] = float(s.iloc[ia] / s.iloc[ip] - 1.0)
            except Exception:
                m.at[i, f"ret_{d}d_prev"] = 0.0
        try:
            vol_s = vol_map[t]
            idx = ia
            if idx >= len(vol_s.index):
                idx = len(vol_s.index)-1
            v = vol_s.iloc[idx]
            m.at[i, "vol_20d"] = float(v) if not pd.isna(v) else 0.0
        except Exception:
            m.at[i, "vol_20d"] = 0.0

    if "prev_EPS" not in m.columns:
        m["prev_EPS"] = 0.0
    if "prev_surprise" not in m.columns:
        m["prev_surprise"] = 0.0
    m["surprise_pct_prev"] = m.apply(lambda r: (abs(r["prev_surprise"]) / abs(r["prev_EPS"])) if (r["prev_EPS"] not in (0, None, np.nan)) else 0.0, axis=1)

    feature_cols = ["prev_EPS", "prev_surprise", "surprise_pct_prev", "ret_1d_prev", "ret_5d_prev", "ret_20d_prev", "vol_20d"]
    for c in feature_cols:
        if c not in m.columns:
            m[c] = 0.0
    m[feature_cols] = m[feature_cols].fillna(0.0)

    m = m[m["ticker"].isin(prices.columns)].copy()

    if sample_limit:
        m = m.sample(min(sample_limit, len(m)), random_state=1).reset_index(drop=True)

    return m, feature_cols

# ---------------------------
# Main / tuning
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", default="output/merged_panel.csv")
    parser.add_argument("--prices", default="output/prices.csv")
    parser.add_argument("--out", default="output/tune_results.pkl")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--sample_limit", type=int, default=None)
    args = parser.parse_args()

    print("Loading data...")
    m, feature_cols = load_and_make_features(args.merged, args.prices, sample_limit=args.sample_limit)
    print("Events after filtering:", len(m))
    if len(m) < 10:
        print("Warning: very small dataset; CV results will be noisy.")

    X = m[feature_cols].values
    y = m["beat"].values

    n_splits = min(args.n_splits, max(2, len(m)//5))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    print(f"Using TimeSeriesSplit with n_splits={n_splits}")

    if USE_XGB:
        print("XGBoost available: using XGBClassifier")
        base_model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", verbosity=0)
        param_grid = {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 4, 6],
            "learning_rate": [0.05, 0.1, 0.2]
        }
    else:
        print("XGBoost not available: using RandomForestClassifier")
        base_model = RandomForestClassifier(random_state=42)
        param_grid = {
            "n_estimators": [100, 200, 400],
            "max_depth": [4, 6, 8]
        }

    # use the built-in scoring string 'roc_auc' to avoid kwargs issues
    scoring = "roc_auc"
    grid = GridSearchCV(base_model, param_grid, cv=tscv, scoring=scoring, n_jobs=1, verbose=2, return_train_score=True)

    print("Running GridSearchCV ... (this may take a while)")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            grid.fit(X, y)
    except Exception as e:
        print("[ERROR] GridSearchCV.fit failed:", repr(e))
        # save partial results if any
        try:
            joblib.dump(grid, args.out)
            print("[INFO] saved partial GridSearchCV object to", args.out)
        except Exception:
            pass
        raise

    print("Best params:", grid.best_params_)
    print("Best CV score (roc_auc):", grid.best_score_)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(grid, args.out)
    print("Saved GridSearchCV object to", args.out)

    cvres = pd.DataFrame(grid.cv_results_)
    top = cvres.sort_values("mean_test_score", ascending=False).head(10)
    print("Top CV combos:")
    print(top[["params", "mean_test_score", "std_test_score", "mean_train_score"]].to_string(index=False))

if __name__ == "__main__":
    main()
