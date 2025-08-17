#!/usr/bin/env python3
"""
Generate a short markdown report in reports/analysis.md summarizing outputs.
"""
import pandas as pd
import os
from textwrap import dedent

OUT_MD = "reports/analysis.md"
os.makedirs("reports", exist_ok=True)

def safe_read_csv(p):
    try:
        return pd.read_csv(p)
    except Exception:
        return None

pred = safe_read_csv("output/final_predictions.csv")
pred_cal = safe_read_csv("output/final_predictions_calibrated.csv")

# Fix: explicitly check for None rather than using `or` with DataFrames
bt_trades = safe_read_csv("output/bt_trades.csv")
if bt_trades is None:
    bt_trades = safe_read_csv("output/bt_trades_from_preds.csv")

bt_daily = safe_read_csv("output/bt_daily.csv")
if bt_daily is None:
    bt_daily = safe_read_csv("output/bt_daily_from_preds.csv")

# tune may be a pickle; skip reading as csv
lines = []
lines.append("# Earnings Surprise Project — Analysis")
lines.append("")
lines.append("## Summary")
lines.append("")
lines.append("- Model trained and saved: `output/final_classifier.joblib`")
if os.path.exists("output/final_classifier_calibrated.joblib"):
    lines.append("- Model calibrated and saved: `output/final_classifier_calibrated.joblib`")
if pred is not None:
    lines.append(f"- Predictions (uncalibrated): `output/final_predictions.csv` — rows: {len(pred)}")
if pred_cal is not None:
    lines.append(f"- Predictions (calibrated): `output/final_predictions_calibrated.csv` — rows: {len(pred_cal)}")
if bt_trades is not None:
    lines.append(f"- Backtest trades: `output/bt_trades.csv` — rows: {len(bt_trades)}")
if bt_daily is not None:
    lines.append(f"- Backtest daily PnL: `output/bt_daily.csv` — rows: {len(bt_daily)}")
lines.append("")
lines.append("## Quick metrics")
if pred_cal is not None:
    lines.append("")
    lines.append("### Calibrated prediction distribution (p_hat_calibrated)")
    # try both column names
    if "p_hat_calibrated" in pred_cal.columns:
        s = pred_cal["p_hat_calibrated"]
    elif "p_hat" in pred_cal.columns:
        s = pred_cal["p_hat"]
    else:
        s = None
    if s is not None:
        lines.append(f"- count: {int(s.count())}, mean: {s.mean():.4f}, std: {s.std():.4f}, min: {s.min():.4f}, max: {s.max():.4f}")

if bt_daily is not None:
    lines.append("")
    lines.append("### Backtest summary")
    if "equity" in bt_daily.columns:
        lines.append(f"- Equity series length: {len(bt_daily)}")

if bt_trades is not None:
    if "ret_fwd" in bt_trades.columns:
        mean = bt_trades["ret_fwd"].mean()
        lines.append(f"- Backtest mean forward ret (all trades): {mean:.4%}")

lines.append("")
lines.append("## Key files (output/)")
lines.append("")
lines.append("- `output/final_classifier.joblib` (model)")
lines.append("- `output/final_classifier_calibrated.joblib` (calibrated model)")
lines.append("- `output/final_predictions.csv` and `output/final_predictions_calibrated.csv`")
lines.append("- `output/bt_trades.csv`, `output/bt_daily.csv`")
lines.append("- Plots: `output/equity_curve.png`, `output/calibration_curve.png`")
lines.append("")
lines.append("## Next recommended actions")
lines.append("")
lines.append(dedent("""\
1. Inspect `output/upcoming_ranked.csv` and `output/upcoming_ranked_top20.csv` for top upcoming events.
2. If you want fresh events, add an AlphaVantage API key to `.env` (ALPHAVANTAGE_API_KEY) and re-run `scripts/run_pipeline.py`.
3. Commit `environment.yml`, `reports/analysis.md`, and `output/` snapshots to git (or zip) for reproducibility.
4. If you plan to trade, refine backtest with transaction costs/slippage & out-of-sample periods.
"""))
with open(OUT_MD, "w") as f:
    f.write("\n".join(lines))
print(f"Wrote {OUT_MD}")
