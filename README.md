# Earnings Surprise Prediction Model

**Objective:** Predict the probability that a public company will **beat** or **miss** quarterly EPS expectations, and evaluate the investment implication via an **event-study backtest** around earnings dates.

## Why it matters (IB/ER angle)
- Anticipating earnings surprises supports **deal timing**, **client advisory**, and **trading ideas**.
- Ties raw data → **model probabilities** → **business recommendation** (positioning before/after prints).

## Approach
1. **Data Ingest**
   - Historical earnings actuals vs. analyst estimates (e.g., Alpha Vantage `EARNINGS`, Finnhub, or paid sources).
   - Prices for event-study backtests (Yahoo Finance via `yfinance`).

2. **Feature Set (initial)**
   - Prior-quarter surprise (%), 4Q rolling beat-rate.
   - Revenue surprise (if available).
   - Momentum & volatility (1m/3m returns, ATR or rolling std).
   - Valuation context (P/E, EV/EBITDA if available).
   - Estimate dispersion (# analysts, stdev of estimates) — optional if your source supports it.
   - Macro backdrop (CPI surprise, ISM PMI level) — optional for v2.
   
3. **Target**
   - Classification: `beat` (actual >= estimate) vs. `miss` (actual < estimate).
   - Also compute **surprise %**: (actual - estimate) / |estimate|.

4. **Models**
   - Baseline: Logistic Regression.
   - Tree-based: RandomForest / XGBoost.
   - Calibration: Platt scaling or isotonic regression (for better probabilities).

5. **Evaluation**
   - AUC, F1 (class imbalance aware).
   - **Calibration curve** (probabilities should be honest).
   - **Event-study backtest**: average excess returns for strategies like:
     - Pre-earnings long top-decile `P(beat)`; hedge with sector ETF.
     - Post-earnings drift: buy confirmed beats at open +1 day, hold 5 days.

6. **Deliverables**
   - `reports/investment_memo.md` — banker-style summary: sector, sample, signal strength, actionable view.
   - `reports/figures/` — key charts.
   - Clean GitHub repo with README and reproducible pipeline.

## Getting Started
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create an API key (if using Alpha Vantage or Finnhub) and set an env var:
   ```bash
   export ALPHAVANTAGE_API_KEY=your_key_here
   # or
   export FINNHUB_API_KEY=your_key_here
   ```
3. Run the pipeline:
   ```bash
   python scripts/run_pipeline.py --tickers data/sp100_tickers.csv --start 2016-01-01 --end 2025-08-14
   ```

## Folder Structure
```
earnings_surprise_project/
  ├── data/                      # raw & processed data (gitignored recommended)
  ├── notebooks/                 # EDA & experiments
  ├── reports/                   # memo + figures
  ├── scripts/                   # CLI entry points
  └── src/                       # python package modules
```

---

### Resume / LinkedIn bullets (customize numbers after results)
- Built an earnings-surprise ML model on S&P 100 with **AUC ~0.70** and well-calibrated probabilities; designed an **event-study** showing **+X% 3-day alpha** post-beat.
- Automated a Python pipeline (data ingest → feature engineering → modeling → backtest) and produced a banker-style **investment memo** with sector takeaways.
