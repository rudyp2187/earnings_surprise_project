#!/usr/bin/env python3
"""
Calibrate a pre-trained classifier using your merged panel.

This version automatically inspects the trained model to determine which feature
names it expects, builds a matching feature matrix from the merged panel,
and then fits a CalibratedClassifierCV (method sigmoid/isotonic).

Usage:
  python3 scripts/calibrate_model.py \
    --merged output/merged_panel.csv \
    --model output/final_classifier.joblib \
    --out output/final_classifier_calibrated.joblib

Notes:
 - The script will look for a binary label column 'beat'. If missing it will derive it as (surprise > 0).
 - The script will attempt to extract expected feature names from the model. If not available,
   it will fall back to using a small list of common features and (if necessary) raise an error.
 - Any missing features in the merged panel will be created and filled with 0.0.
"""

import argparse
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.validation import check_is_fitted

# A small set of candidate features we commonly use in this repo.
# These are only used as a fallback if the model doesn't publish feature names.
FALLBACK_FEATURE_CANDIDATES = [
    "prev_EPS",
    "prev_surprise",
    "EPS",
    "reportedEPS",
    "estimatedEPS",
    "surprise",
    "surprise_pct_prev",
    "surprisePercentage",
    "ret_1d_prev",
    "ret_5d_prev",
    "ret_20d_prev",
    "vol_20d",
]


def load_merged(path):
    print(f"[INFO] Loading merged panel: {path}")
    df = pd.read_csv(path, low_memory=False)
    return df


def infer_label(df, label_col=None):
    if label_col and label_col in df.columns:
        print(f"[INFO] Using provided label column: {label_col}")
        y = df[label_col].copy()
    elif "beat" in df.columns:
        print("[INFO] Found 'beat' column — using as label.")
        y = df["beat"].copy()
    elif "surprise" in df.columns:
        print("[INFO] No 'beat' column — deriving label from 'surprise > 0'.")
        y = (pd.to_numeric(df["surprise"], errors="coerce") > 0).astype(int)
    else:
        raise SystemExit("[ERROR] Cannot find a label column ('beat' or 'surprise'). Provide one with --label-col.")
    mask = y.notna()
    print(f"[INFO] Label rows non-null: {mask.sum()} / {len(y)}")
    return y.astype(int), mask


def get_model_expected_features(model):
    """
    Try multiple strategies to infer the feature names and order the model expects.
    Returns list of names or raises informative error.
    """
    # 1) scikit-learn style attribute
    if hasattr(model, "feature_names_in_"):
        try:
            names = list(model.feature_names_in_)
            print(f"[INFO] Extracted feature names from model.feature_names_in_ (count={len(names)})")
            return names
        except Exception:
            pass

    # 2) XGBoost booster metadata
    try:
        if hasattr(model, "get_booster"):
            booster = model.get_booster()
            if booster is not None:
                # booster.feature_names is either a list or None
                names = booster.feature_names
                if names:
                    print(f"[INFO] Extracted feature names from model.get_booster().feature_names (count={len(names)})")
                    return list(names)
    except Exception:
        # fallthrough
        pass

    # 3) scikit-learn n_features_in_ -> we can only know number, not names
    if hasattr(model, "n_features_in_"):
        n = int(getattr(model, "n_features_in_"))
        print(f"[WARN] Model exposes n_features_in_={n} but no names. Attempting to use fallback candidate names.")
        # try to pick first n names from fallback candidates
        if n <= len(FALLBACK_FEATURE_CANDIDATES):
            names = FALLBACK_FEATURE_CANDIDATES[:n]
            print(f"[INFO] Using fallback feature names (count={len(names)})")
            return names
        else:
            raise RuntimeError(
                "[ERROR] Model expects more features than fallback candidate list. "
                "Train/persist the model with feature names, or supply a --features list."
            )

    # 4) last resort: try to get feature_names attribute
    if hasattr(model, "feature_names"):
        names = getattr(model, "feature_names")
        if names:
            print(f"[INFO] Extracted feature names from model.feature_names (count={len(names)})")
            return list(names)

    # cannot determine
    raise RuntimeError(
        "[ERROR] Could not determine expected feature names from the model. "
        "Ensure you trained the model from a pandas DataFrame so feature names were recorded, "
        "or pass --features with a comma-separated list of feature names."
    )


def build_X_for_model(df, expected_feature_names):
    """
    Build a DataFrame X with exactly the expected_feature_names (in that order).
    Missing columns are created and filled with 0.0; values coerced to numeric.
    """
    X = pd.DataFrame(index=df.index)
    missing = []
    for feat in expected_feature_names:
        if feat in df.columns:
            X[feat] = pd.to_numeric(df[feat], errors="coerce")
        else:
            X[feat] = 0.0
            missing.append(feat)
    if missing:
        print(f"[WARN] Created {len(missing)} missing feature(s) and filled with 0.0: {missing}")
    # fill any remaining NaNs with 0.0 for safety
    X = X.fillna(0.0)
    # ensure ordering
    X = X[expected_feature_names]
    return X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--merged", required=True, help="Path to merged_panel.csv")
    p.add_argument("--model", default="output/final_classifier.joblib", help="Path to trained classifier joblib")
    p.add_argument("--out", default="output/final_classifier_calibrated.joblib", help="Path to save calibrated model")
    p.add_argument("--label-col", default=None, help="Label column in merged panel (optional). If not provided, uses 'beat' or derives from 'surprise'.")
    p.add_argument("--features", default=None, help="Comma-separated list of feature columns to use (optional). If provided, overrides auto-detection.")
    p.add_argument("--method", default="sigmoid", choices=["sigmoid", "isotonic"], help="Calibration method")
    p.add_argument("--cv", default="prefit", help="CV parameter for CalibratedClassifierCV: 'prefit' or integer (k-fold).")
    args = p.parse_args()

    if not os.path.exists(args.merged):
        raise SystemExit(f"[ERROR] merged file not found: {args.merged}")
    if not os.path.exists(args.model):
        raise SystemExit(f"[ERROR] trained model not found: {args.model}")

    df = load_merged(args.merged)
    y_series, mask = infer_label(df, label_col=args.label_col)

    # load model
    print(f"[INFO] Loading trained model: {args.model}")
    model = joblib.load(args.model)

    # determine expected features
    if args.features:
        expected = [c.strip() for c in args.features.split(",") if c.strip()]
        print(f"[INFO] Using user-supplied feature list (count={len(expected)})")
    else:
        try:
            expected = get_model_expected_features(model)
        except Exception as e:
            raise SystemExit(str(e))

    # build X for masked rows (label non-null)
    X_all = build_X_for_model(df, expected)
    X = X_all.loc[mask, :].reset_index(drop=True)
    y = y_series.loc[mask].reset_index(drop=True)

    if X.shape[0] != y.shape[0]:
        raise SystemExit(f"[ERROR] Shape mismatch after masking: X={X.shape} y={y.shape}")

    print(f"[INFO] Feature matrix shape (for calibration): {X.shape}")
    print(f"[INFO] Label distribution:\n{y.value_counts().to_string()}")

    # Calibrator setup
    cv_param = args.cv
    if cv_param == "prefit":
        cv_for_cal = "prefit"
    else:
        try:
            cv_for_cal = int(cv_param)
        except Exception:
            print("[WARN] Could not parse --cv; defaulting to 'prefit'")
            cv_for_cal = "prefit"

    # If the model isn't fitted (unusual), the user likely wants to pass an unfitted estimator for internal training;
    # but in our typical flow the model is prefit so we use cv='prefit'.
    try:
        # quick check whether model is fitted
        check_is_fitted(model)
        model_fitted = True
    except Exception:
        model_fitted = False

    if cv_for_cal == "prefit" and not model_fitted:
        raise SystemExit("[ERROR] You passed --cv prefit but the model appears not to be fitted. "
                         "Either pass a fitted model or set --cv to an integer to fit during calibration.")

    print(f"[INFO] Calibrating with method={args.method}, cv={cv_for_cal} ...")
    cal = CalibratedClassifierCV(model, method=args.method, cv=cv_for_cal)

    # Fit the calibrator (this will call model.predict_proba on X internally)
    cal.fit(X, y)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    joblib.dump(cal, args.out)
    print(f"[INFO] Saved calibrated model -> {args.out}")

    # dump the data used for calibration for reproducibility
    sample_out = os.path.splitext(args.out)[0] + "_cal_data.csv"
    pd.concat([X.reset_index(drop=True), y.reset_index(drop=True).rename("label")], axis=1).to_csv(sample_out, index=False)
    print(f"[INFO] Saved calibration data -> {sample_out}")


if __name__ == "__main__":
    main()
