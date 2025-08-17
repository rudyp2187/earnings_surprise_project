import pandas as pd

def add_lagged_surprises(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.copy()
    if "surprise" not in df.columns:
        df["surprise"] = pd.NA
    df = df.sort_values(["ticker", "fiscalDateEnding"]).reset_index(drop=True)
    df["prev_surprise"] = df.groupby("ticker")["surprise"].shift(1)
    return df

def add_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]
    returns = df.pct_change().fillna(0)
    returns = returns.reset_index()
    # Use the actual reset_index column name (could be 'Date' or something else).
    id_col = returns.columns[0]
    returns = returns.rename(columns={id_col: "Date"})
    long = returns.melt(id_vars="Date", var_name="feature_ticker", value_name="value")
    return long
