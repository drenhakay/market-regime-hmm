from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
DATA_DIR.mkdir(exist_ok=True)

# AbsReturn dropped: it is a function of Return, so the full covariance goes singular
FEATURE_COLS: list[str] = ['Return', 'Vol20', 'Range']


# end is exclusive in yfinance
def load_prices(
    ticker: str = '^GSPC', start: str = '2000-01-01', end: str = '2026-09-10'
) -> pd.DataFrame:
    """
    Download daily OHLC (auto-adjusted) from yfinance; cache to data/ as parquet.
    """
    cache = DATA_DIR / f'{ticker}.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    else:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[['Open', 'High', 'Low', 'Close']]
    df = df.dropna()
    df.to_parquet(cache)
    return df


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Causal daily feature frame indexed by date, columns == FEATURE_COLS.
    """
    close = prices['Close']
    log_ret = np.log(close).diff() * 100
    vol_20 = log_ret.rolling(20).std()
    log_range = np.log(prices['High'] / prices['Low']) * 100
    features = pd.DataFrame(
        {
            'Return': log_ret,
            'Vol20': vol_20,
            'Range': log_range,
        }
    )
    features = features.dropna()
    return features


def std_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Causal daily features standardised by the previous day's EWMA volatility: ZRet is the log
    return over it, ZRange the log of the log high-low range over it. Starts on the same date as
    build_features; zero-range days are dropped.
    """
    close = prices['Close']
    r = np.log(close).diff()
    s_prev = np.sqrt(ewma_var(close)).shift(1)

    z_ret = r / s_prev
    z_range = np.log(np.log(prices['High'] / prices['Low']) / s_prev)
    df = pd.DataFrame({'ZRet': z_ret, 'ZRange': z_range})
    df = df.replace([np.inf, -np.inf], np.nan).iloc[20:].dropna()
    return df


FEATURE_SETS = {'current': build_features, 'std': std_features}


def emissions(
    prices: pd.DataFrame, feature_set: str = 'current'
) -> tuple[np.ndarray, pd.DatetimeIndex, pd.Series]:
    """
    Feature matrix X, its dates and next_day_ret, aligned so row i is known at the close of
    dates[i] and next_day_ret[i] is the simple return from close[i] to close[i+1].

    feature_set picks a key from FEATURE_SETS.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f'unknown feature_set {feature_set!r}, choose from {list(FEATURE_SETS)}')

    close = prices['Close']
    df = FEATURE_SETS[feature_set](prices)
    # simple return, since the backtest compounds with (1 + r).cumprod()
    nxt = close.pct_change().shift(-1)
    combined = df.join(nxt.rename('next_ret')).dropna()
    X = combined[df.columns].to_numpy()
    dates = combined.index
    next_day_ret = combined['next_ret']
    return (X, dates, next_day_ret)


def clean_ticker(ticker: str) -> str:
    new_ticker = ticker.removeprefix('^')
    return new_ticker


def ewma_var(close: pd.Series, lam: float = 0.94) -> pd.Series:
    """
    EWMA daily variance of log returns
    """
    r = np.log(close).diff()
    r2 = r**2
    blend = r2.ewm(alpha=1 - lam, adjust=False).mean()
    return blend
