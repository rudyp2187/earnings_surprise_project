# Earnings Surprise Signal — Investment Memo (Template)

**Author:** Your Name  
**Date:** 2025-08-14

## 1) Executive Summary
- Scope: Universe (e.g., S&P 100), sample period.
- Signal: Model predicts P(beat) for quarterly EPS.
- Result: (e.g.) Top-decile names delivered +X% avg 3-day excess returns post-print.

## 2) Data & Methodology
- Data: Source(s) for earnings and prices; cleaning steps.
- Features: Lagged surprises, momentum, volatility, valuation (if available).
- Model: Logistic / XGBoost; calibration.

## 3) Validation
- AUC: __
- Calibration: (well / under / over)
- Robustness: Walk-forward split; sector-neutral checks.

## 4) Event Study (Trading Implication)
- Pre-earnings positioning: Describe strategy and risk controls.
- Post-earnings drift: Describe strategy and holding horizon.
- Transaction costs: Assumptions.

## 5) Risks & Limitations
- Data quality (estimate feeds), survivorship bias, look-ahead bias.
- Regime dependence (macro shifts).

## 6) Recommendations
- Practical use within IB/ER workflows.
- What to monitor going forward.
