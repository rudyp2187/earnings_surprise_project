# scripts/sanity_check.py
import pandas as pd
import numpy as np
import sys

merged_path = "output/merged_panel.csv"
pred_path = "output/predictions_test.csv"

print("Loading", merged_path)
m = pd.read_csv(merged_path)
print("Columns:", list(m.columns))
print("Total rows (events):", len(m))
print("Unique tickers:", m['ticker'].nunique() if 'ticker' in m.columns else "no 'ticker' col")
if 'earnings_date' in m.columns:
    print("Earnings date range:", m['earnings_date'].min(), "->", m['earnings_date'].max())
else:
    print("No earnings_date column present")

# basic class balance (if surprise/beat exists)
if 'surprise' in m.columns:
    beat = (m['surprise'] > 0).astype(int)
    print("Label derived from 'surprise':")
    print(beat.value_counts(dropna=False))
elif 'EPS' in m.columns and 'prev_EPS' in m.columns:
    beat = (m['EPS'] > m['prev_EPS']).astype(int)
    print("Label derived from EPS-prev_EPS:")
    print(beat.value_counts(dropna=False))
else:
    print("No columns to derive label from (surprise/EPS).")

# per-ticker event counts (small datasets are common cause of perfect metrics)
if 'ticker' in m.columns:
    print("Events per ticker (top 10):")
    print(m['ticker'].value_counts().head(10))

# Check for duplicated events (same ticker + same earnings_date)
if {'ticker','earnings_date'}.issubset(m.columns):
    dups = m.duplicated(subset=['ticker','earnings_date']).sum()
    print("Duplicate ticker+earnings_date rows:", dups)

# Check features ranges / simple leak detection: see correlations of numeric columns with label
print("\nNumeric columns sample and correlation with derived beat (if available):")
num = m.select_dtypes(include=[np.number]).columns.tolist()
if num:
    print("Numeric columns:", num[:30])
    if 'surprise' in m.columns:
        print("Correlation with surprise:")
        print(m[num].corr()['surprise'].sort_values(ascending=False).head(10))
    else:
        print("No 'surprise' column — skipping corr test")

# If predictions exist, show distribution and counts
try:
    preds = pd.read_csv(pred_path)
    print("\nPredictions file loaded:", pred_path)
    if 'p_hat' in preds.columns:
        print("p_hat summary:")
        print(preds['p_hat'].describe())
        print("Top few predictions:")
        print(preds.sort_values('p_hat', ascending=False).head(10)[['ticker','earnings_date','p_hat']])
    else:
        print("No p_hat column in predictions")
except FileNotFoundError:
    print("\nNo predictions file found at", pred_path)

print("\nSanity check done.")
