# Earnings Surprise Project — Analysis

## Summary

- Model trained and saved: `output/final_classifier.joblib`
- Model calibrated and saved: `output/final_classifier_calibrated.joblib`
- Predictions (uncalibrated): `output/final_predictions.csv` — rows: 135
- Predictions (calibrated): `output/final_predictions_calibrated.csv` — rows: 449
- Backtest trades: `output/bt_trades.csv` — rows: 170
- Backtest daily PnL: `output/bt_daily.csv` — rows: 34

## Quick metrics

### Calibrated prediction distribution (p_hat_calibrated)
- count: 449, mean: 0.8262, std: 0.1382, min: 0.3035, max: 0.9565

### Backtest summary
- Backtest mean forward ret (all trades): 0.8011%

## Key files (output/)

- `output/final_classifier.joblib` (model)
- `output/final_classifier_calibrated.joblib` (calibrated model)
- `output/final_predictions.csv` and `output/final_predictions_calibrated.csv`
- `output/bt_trades.csv`, `output/bt_daily.csv`
- Plots: `output/equity_curve.png`, `output/calibration_curve.png`

## Next recommended actions

1. Inspect `output/upcoming_ranked.csv` and `output/upcoming_ranked_top20.csv` for top upcoming events.
2. If you want fresh events, add an AlphaVantage API key to `.env` (ALPHAVANTAGE_API_KEY) and re-run `scripts/run_pipeline.py`.
3. Commit `environment.yml`, `reports/analysis.md`, and `output/` snapshots to git (or zip) for reproducibility.
4. If you plan to trade, refine backtest with transaction costs/slippage & out-of-sample periods.
