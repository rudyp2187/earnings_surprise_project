import pandas as pd
import numpy as np

def event_study(earnings_df: pd.DataFrame, prices_wide: pd.DataFrame, probs: pd.Series, horizon_days: int = 3, top_quantile: float = 0.9):
    """
    earnings_df: rows with at least ['ticker','earnings_date'] aligned to probs index
    prices_wide: DataFrame of prices (Date x tickers)
    probs: Series of predicted P(beat), index aligned to earnings_df rows used for prediction
    Returns average excess return over horizon for high-probability decile vs. the rest.
    """
    df = earnings_df.loc[probs.index].copy()
    df['pbeat'] = probs.values
    cut = df['pbeat'].quantile(top_quantile)
    long = df[df['pbeat'] >= cut]
    # compute future returns from t+1 open/close simplification using daily close
    prices = prices_wide.copy()
    prices = prices.sort_index()
    rets = prices.pct_change()
    out = []
    for _, row in long.iterrows():
        tkr = row['ticker']
        dt = row['earnings_date']
        try:
            loc = prices.index.get_loc(dt, method='bfill')
            r = rets.iloc[loc+1: loc+1+horizon_days][tkr].sum()  # simple sum of daily returns over horizon
            out.append(r)
        except Exception:
            continue
    return pd.Series(out).mean() if out else np.nan
