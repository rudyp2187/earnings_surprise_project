Release: Earnings Surprise Project — Finalized outputs
Date: $(date --iso-8601=seconds 2>/dev/null || date)

Summary:
- Finalized trade and daily CSV outputs after recomputing missing forward returns and dropping a handful of events without price coverage.
- Backtest and report regenerated.

Key final metrics:
- Trades used (non-missing): 271
- Missing trade rows dropped: 5
- Per-trade forward return (mean): 0.007641 (≈0.7641%)
- Trade-level wins / losses / win-rate: 166 / 105 / 0.6125
- Approx cumulative factor across trades (prod(1+ret)): 6.9855
- Daily-series observations (compounded within-date): 59
- Approx annualized Sharpe (from daily series): 5.4334
- Max drawdown (from earlier run): (see reports/analysis.md for plot)

Files written:
- output/bt_trades.csv
- output/bt_daily.csv
- output/bt_trades_recomputed.csv
- Plots: output/trade_return_hist.png, output/equity_curve_from_trades.png
- Report: reports/analysis.md

Notes:
- I patched `scripts/finalize_postproc.py` to be more robust when exact price-date matches are missing; fallback uses bfill/searchsorted + ffill/bfill prices for the window.
- I filtered `output/merged_panel.csv` for events with price_date >= prices start (2010-01-04) to avoid events outside price coverage.
