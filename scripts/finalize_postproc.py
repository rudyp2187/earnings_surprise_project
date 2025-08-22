#!/usr/bin/env python3
"""
scripts/finalize_postproc.py (robust version)

Post-process pipeline outputs:
- Map events to prior trading day in prices.csv
- Recompute forward returns ret_fwd for given hold_days
- Produce bt_trades_recomputed.csv, bt_daily_recomputed.csv, bt_trades_with_costs.csv
- Produce decile_perf.csv, trade histogram, equity curve
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--merged', default='output/merged_panel.csv')
    p.add_argument('--prices', default='output/prices.csv')
    p.add_argument('--out_trades', default='output/bt_trades_recomputed.csv')
    p.add_argument('--out_daily', default='output/bt_daily_recomputed.csv')
    p.add_argument('--hold_days', type=int, default=3)
    p.add_argument('--cost', type=float, default=0.001)
    p.add_argument('--plots_dir', default='output')
    return p.parse_args()

def load_prices(prices_path):
    df = pd.read_csv(prices_path, parse_dates=True)
    cols = df.columns.tolist()
    if 'Date' in cols:
        df = df.set_index(pd.to_datetime(df['Date']).dt.tz_localize(None))
        df = df.drop(columns=['Date'])
    else:
        # assume first column is date
        first = cols[0]
        df = df.rename(columns={first: 'Date'})
        df = df.set_index(pd.to_datetime(df['Date']).dt.tz_localize(None))
        df = df.drop(columns=['Date'])
    df.index.name = 'Date'
    df = df.sort_index()
    return df

def map_event_to_price_date(events, prices_index):
    ev = events.copy()
    # Parse earnings_date column robustly
    if 'earnings_date' not in ev.columns:
        # fallback: if reportedDate exists, use that
        if 'reportedDate' in ev.columns:
            ev['earnings_date'] = ev['reportedDate']
        else:
            ev['earnings_date'] = pd.NaT
    ev['earnings_date_ts'] = pd.to_datetime(ev['earnings_date'], errors='coerce')
    # normalize to date (no time, no tz)
    ev['earnings_date_naive'] = ev['earnings_date_ts'].dt.tz_convert(None).dt.normalize() if ev['earnings_date_ts'].dt.tz is not None else ev['earnings_date_ts'].dt.normalize()
    price_dates = pd.DatetimeIndex(prices_index).normalize()
    # ffill: last trading day <= earnings_date
    idxer = price_dates.get_indexer(ev['earnings_date_naive'].values, method='ffill')
    ev['price_date_mapped'] = pd.NaT
    mask_ok = idxer >= 0
    ev.loc[mask_ok, 'price_date_mapped'] = price_dates[idxer[mask_ok]]
    return ev

def compute_forward_return(row, prices_df, ticker_col, hold_days):
    import numpy as np
    import pandas as pd
    date = row.get('price_date', None)
    if pd.isna(date):
        return np.nan
    try:
        ts = pd.to_datetime(date)
    except Exception:
        return np.nan
    if getattr(ts, 'tzinfo', None) is not None:
        ts = ts.tz_convert(None).tz_localize(None)
    else:
        ts = pd.Timestamp(ts)
    ticker = row.get(ticker_col) or row.get('ticker') or row.get('ticker_y') or row.get('ticker_x')
    if ticker is None or ticker not in prices_df.columns:
        return np.nan
    idx = prices_df.index
    try:
        pos = idx.get_indexer([ts], method=None)[0]
    except Exception:
        pos = -1
    if pos == -1:
        try:
            pos = idx.get_indexer([ts], method='bfill')[0]
        except Exception:
            pos = idx.searchsorted(ts)
            if isinstance(pos, (list, tuple)):
                pos = int(pos[0]) if len(pos) else -1
    if pos == -1 or pos is None or pos >= len(prices_df):
        return np.nan
    start_pos = int(pos)
    end_pos = start_pos + int(hold_days)
    if end_pos >= len(prices_df):
        return np.nan
    start_price = prices_df.iloc[start_pos][ticker]
    end_price = prices_df.iloc[end_pos][ticker]
    if pd.isna(start_price) or pd.isna(end_price):
        series = prices_df[ticker].copy()
        series = series.ffill().bfill()
        try:
            start_price = series.iloc[start_pos]
            end_price = series.iloc[end_pos]
        except Exception:
            return np.nan
    if pd.isna(start_price) or pd.isna(end_price) or start_price == 0:
        return np.nan
    try:
        ret = (float(end_price) / float(start_price)) - 1.0
    except Exception:
        return np.nan
    return float(ret)
def make_plots_and_summaries(tr_valid, daily_returns, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    hist_path = outdir / 'trade_return_hist.png'
    plt.figure(figsize=(6,4))
    tr_valid['ret_fwd'].hist(bins=50)
    plt.title('trade ret_fwd distribution')
    plt.xlabel('ret_fwd'); plt.ylabel('count')
    plt.tight_layout(); plt.savefig(hist_path); plt.close()

    equity_path = None
    if daily_returns is not None and len(daily_returns) > 0:
        equity = (1 + daily_returns).cumprod()
        plt.figure(figsize=(8,4))
        equity.plot()
        plt.title('Equity curve (calendar days)')
        plt.ylabel('Equity (factor)')
        plt.xlabel('Date')
        plt.tight_layout()
        equity_path = outdir / 'equity_curve_from_trades.png'
        plt.savefig(equity_path); plt.close()
    return hist_path, equity_path

def main():
    args = parse_args()
    merged_p = Path(args.merged)
    prices_p = Path(args.prices)
    if not merged_p.exists() or not prices_p.exists():
        print("Missing files:", merged_p.exists(), prices_p.exists())
        sys.exit(1)

    merged = pd.read_csv(str(merged_p))
    prices = load_prices(str(prices_p))
    print(f"Prices index range: {prices.index.min().date()} -> {prices.index.max().date()}; columns: {list(prices.columns)}")

    # choose ticker column robustly
    ticker_col = None
    for c in ('ticker_y','ticker_x','ticker'):
        if c in merged.columns:
            ticker_col = c; break
    if ticker_col is None:
        print("No ticker column found in merged_panel.csv; abort.")
        sys.exit(1)
    print("Using ticker column:", ticker_col)

    mapped = map_event_to_price_date(merged, prices.index)
    mapped['price_date_was'] = mapped.get('price_date', pd.Series(pd.NaT, index=mapped.index))

    n_total = len(mapped)
    n_mapped_missing = mapped['price_date_mapped'].isna().sum()
    print(f"Total events: {n_total}, missing mapped price_date: {n_mapped_missing}. Earliest price row: {prices.index.min().normalize()}")

    mapped['ticker_for_price'] = mapped[ticker_col].astype(str)

    # compute recomputed forward ret into separate column
    mapped['ret_fwd_recomputed'] = mapped.apply(lambda r: compute_forward_return(r, prices, r['ticker_for_price'], args.hold_days), axis=1)

    # Build trades DataFrame robustly:
    trades = mapped.copy()
    # ensure ret_fwd column exists (some run outputs may have it, some may not)
    if 'ret_fwd' not in trades.columns:
        trades['ret_fwd'] = pd.NA
    # fill missing ret_fwd from recomputed column
    trades['ret_fwd'] = trades['ret_fwd'].fillna(trades['ret_fwd_recomputed'])
    # unify p_hat presence
    if 'p_hat' not in trades.columns:
        if 'p_hat_calibrated' in trades.columns:
            trades['p_hat'] = trades['p_hat_calibrated']
        else:
            trades['p_hat'] = pd.NA

    # Build output minimal trades table
    out_cols = []
    # prefer earnings_date if present
    if 'earnings_date' in trades.columns:
        out_cols.append('earnings_date')
    elif 'reportedDate' in trades.columns:
        out_cols.append('reportedDate')
    out_cols += ['ticker_for_price','p_hat','ret_fwd','price_date_mapped']
    trades_out = trades[out_cols].rename(columns={'ticker_for_price':'ticker','price_date_mapped':'price_date'})

    trades_out['missing_ret'] = trades_out['ret_fwd'].isna()
    trades_out.to_csv(args.out_trades, index=False)
    print(f"Wrote trades to {args.out_trades}. Rows: {len(trades_out)}. Missing ret_fwd: {trades_out['missing_ret'].sum()}")

    # valid trades: drop NA ret_fwd
    tr_valid = trades_out.dropna(subset=['ret_fwd']).copy()
    if len(tr_valid) == 0:
        print("No valid trades with ret_fwd available. Exiting.")
        sys.exit(0)
    tr_valid['ret_fwd'] = tr_valid['ret_fwd'].astype(float)
    tr_valid['ret_net'] = tr_valid['ret_fwd'] - args.cost
    tr_valid.to_csv(Path(args.out_trades).with_name('bt_trades_with_costs.csv'), index=False)

    # daily series
    tr_valid['date'] = pd.to_datetime(tr_valid['price_date']).dt.normalize()
    daily = tr_valid.groupby('date')['ret_fwd'].apply(lambda g: (1+g).prod() - 1).sort_index().reset_index(name='avg_ret')
    daily['n_trades'] = tr_valid.groupby('date').size().reindex(daily['date']).values
    daily = daily[['date','n_trades','avg_ret']]
    daily['avg_bench'] = pd.NA
    daily['avg_alpha'] = pd.NA
    daily.to_csv(args.out_daily, index=False)
    print(f"Wrote daily series to {args.out_daily}. Rows: {len(daily)}")

    # trade-level diagnostics
    s = tr_valid['ret_fwd']
    print("\n--- Trade-level ret_fwd summary (valid trades) ---")
    print(s.describe().to_string())
    wins = (s>0).sum(); losses = (s<=0).sum(); n=len(s)
    print(f"Wins: {wins}  Losses: {losses}  Win rate: {wins/n if n else np.nan:.4f}")
    cum_factor = float((1 + s).prod()) if (s.abs() < 100).all() else np.nan
    print("Approx cumulative factor across trades:", cum_factor)

    # decile performance if p_hat present
    if 'p_hat' in tr_valid.columns and tr_valid['p_hat'].notna().any():
        try:
            tr_valid['decile'] = pd.qcut(tr_valid['p_hat'].astype(float), 10, labels=False, duplicates='drop')
            agg = tr_valid.groupby('decile').agg(n=('ret_fwd','size'), mean_ret=('ret_fwd','mean'), win_rate=('ret_fwd', lambda x: (x>0).mean())).sort_index(ascending=False)
            agg.to_csv(Path(args.out_trades).with_name('decile_perf.csv'))
            print("Wrote decile_perf.csv")
            print(agg.to_string())
        except Exception as e:
            print("Could not compute deciles:", e)

    # cost sensitivity
    print("\nCost sensitivity (flat cost applied to each trade ret):")
    for cost in [0.0, 0.0005, 0.001, 0.002, 0.005]:
        net = tr_valid['ret_fwd'] - cost
        if (net.abs() < 100).all():
            print(f"cost={cost:.4f} mean_net={net.mean():.6f} cum_factor={float((1+net).prod()):.3f}")

    # plots
    hist_path, equity_path = make_plots_and_summaries(tr_valid, daily.set_index('date')['avg_ret'] if len(daily)>0 else None, args.plots_dir)
    print(f"\nSaved histogram: {hist_path}")
    if equity_path:
        print(f"Saved equity curve: {equity_path}")

    # quick sanity: price_date <= earnings_date?
    if 'earnings_date' in merged.columns:
        try:
            ed = pd.to_datetime(merged['earnings_date'], errors='coerce').dt.tz_convert(None).dt.normalize()
            pdm = pd.to_datetime(trades_out['price_date'], errors='coerce').dt.tz_convert(None).dt.normalize()
            mask = ~pdm.isna() & ~ed.isna()
            print("price_date <= earnings_date? ", (pdm[mask] <= ed[mask]).all())
        except Exception:
            print("Could not compute price_date <= earnings_date check.")

    print("\nDONE.")

if __name__ == '__main__':
    main()
