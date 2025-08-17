#!/usr/bin/env python3
"""
Predict upcoming events and produce a ranked CSV using the calibrated model.

Usage:
    conda activate esproj
    cd ~/Downloads/earnings_surprise_project
    export PYTHONPATH="$PWD"
    python scripts/predict_upcoming.py --merged output/merged_panel.csv --model output/final_classifier_calibrated.joblib --caldata output/final_classifier_calibrated_cal_data.csv --top_k 50 --out output/upcoming_ranked.csv
"""
import argparse
import joblib
import pandas as pd
import os
import sys
from datetime import datetime, timezone

def load_args():
    p = argparse.ArgumentParser()
    p.add_argument("--merged", required=True, help="merged panel csv (events)")
    p.add_argument("--model", required=True, help="calibrated model (joblib)")
    p.add_argument("--caldata", required=False, default=None, help="calibration data CSV (to get feature columns/order)")
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--out", required=True)
    p.add_argument("--as_of", required=False, default=None, help="ISO date to consider as 'today' for upcoming filter (e.g. 2025-08-01)")
    return p.parse_args()

def main():
    args = load_args()

    for f in (args.merged, args.model):
        if not os.path.exists(f):
            print(f"[ERROR] missing: {f}")
            sys.exit(1)

    m = pd.read_csv(args.merged, low_memory=False)
    cal = joblib.load(args.model)

    # try to derive features list: prefer explicit caldata file; else try to find in joblib attributes
    if args.caldata and os.path.exists(args.caldata):
        cal_df = pd.read_csv(args.caldata)
        features = [c for c in cal_df.columns if c != "label"]
    else:
        # try some common attributes
        features = getattr(cal, "feature_names_in_", None)
        if features is None:
            features = getattr(getattr(cal, "estimator", cal), "feature_names_in_", None)
        if features is None:
            # fallback: guess from merged panel intersection with common columns
            candidate = ['prev_EPS','prev_surprise','reportedEPS','estimatedEPS','EPS','surprise','surprise_pct_prev','surprisePercentage','ret_1d_prev','ret_5d_prev','ret_20d_prev','vol_20d','ret_20d_prev','ret_1d_prev','ret_5d_prev']
            features = [c for c in candidate if c in m.columns]
            print("[WARN] No explicit feature list found. Using fallback candidate features:", features)

    # build X in that column order
    X = pd.DataFrame(index=m.index)
    for feat in features:
        if feat in m.columns:
            X[feat] = pd.to_numeric(m[feat], errors="coerce").fillna(0.0)
        else:
            X[feat] = 0.0
            print(f"[WARN] feature not in merged panel, filled with zeros: {feat}")
    X = X[features]

    # filter for upcoming: earnings_date after date parameter (if present)
    if "earnings_date" in m.columns:
        if args.as_of:
            as_of = pd.to_datetime(args.as_of)
        else:
            as_of = pd.Timestamp.now(tz=timezone.utc)
        try:
            m['earnings_date_ts'] = pd.to_datetime(m['earnings_date'])
            is_upcoming = m['earnings_date_ts'] >= as_of
            if is_upcoming.sum() == 0:
                print("[INFO] No upcoming events after as_of; using entire merged panel.")
            else:
                keep_idx = m[is_upcoming].index
                X = X.loc[keep_idx]
                m = m.loc[keep_idx]
        except Exception as e:
            print("[WARN] Couldn't parse earnings_date; continuing with full panel.", e)

    # predict probabilities
    try:
        p = cal.predict_proba(X)[:, 1]
    except Exception as e:
        print("[ERROR] predict_proba failed:", e)
        # try using base estimator
        try:
            p = getattr(cal, "predict", cal.predict_proba)(X)
            if p.ndim > 1:
                p = p[:, 1]
        except Exception as e2:
            print("[ERROR] fallback prediction also failed:", e2)
            sys.exit(1)

    out = m.copy()
    out["p_hat_calibrated"] = pd.Series(p, index=X.index)
    out = out.sort_values("p_hat_calibrated", ascending=False)
    out.to_csv(args.out, index=False)
    print(f"[INFO] Saved upcoming ranked -> {args.out} (rows={len(out)})")
    # also write a small top_k csv
    topk = out.head(args.top_k)
    short_out = os.path.splitext(args.out)[0] + f"_top{args.top_k}.csv"
    topk.to_csv(short_out, index=False)
    print(f"[INFO] Saved top-{args.top_k} -> {short_out}")

if __name__ == "__main__":
    main()
