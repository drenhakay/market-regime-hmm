"""
Price loading and caching, the fixed cleaning rule, and the feature sets the models are fitted on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from regime_hmm.scales import Scale, ewma, parkinson_overnight


@dataclass(frozen=True)
class FeatureSet:
    """
    Everything needed to build, fit and read one feature set.

    name: label used in error messages and results
    builder: function from an OHLC price frame and the scale's daily variance (None if there
        is no scale) to a frame of features, one row per day
    columns: feature columns, in the order builder returns them
    rank_col: column whose state means order the states from calm to stressed
    ret_col: column holding the daily return, used for variance forecasts
    scale: function from prices to the daily variance known at each close (presets in
        regime_hmm.scales). The builder standardises by its previous-day value and
        RegimeHMM.predict_variance multiplies by it; None means no variance forecasts

    Build features with features(prices), which computes the scale once and passes it on.
    """

    name: str
    builder: Callable[[pd.DataFrame, pd.Series | None], pd.DataFrame]
    columns: tuple[str, ...]
    rank_col: str
    ret_col: str
    scale: Scale | None = None

    def __post_init__(self) -> None:
        if self.rank_col not in self.columns:
            raise ValueError(
                f'feature set {self.name!r}: rank_col {self.rank_col!r} '
                f'is not one of {self.columns}'
            )
        if self.ret_col not in self.columns:
            raise ValueError(
                f'feature set {self.name!r}: ret_col {self.ret_col!r} is not one of {self.columns}'
            )

    @property
    def rank_idx(self) -> int:
        return self.columns.index(self.rank_col)

    @property
    def ret_idx(self) -> int:
        return self.columns.index(self.ret_col)

    def features(self, prices: pd.DataFrame) -> pd.DataFrame:
        var = None if self.scale is None else self.scale(prices)
        return self.builder(prices, var)


DATA_DIR = Path(__file__).resolve().parents[2] / 'data'
DATA_DIR.mkdir(exist_ok=True)

# AbsReturn dropped: it is a function of Return, so the full covariance goes singular
FEATURE_COLS: list[str] = ['Return', 'Vol20', 'Range']


# end is exclusive in yfinance
def clean_ohlc(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Fixed data rule for markets that were never inspected: drop duplicate dates and rows with a
    missing or non-positive price, and widen High and Low where Open or Close lies outside them.
    Returns the cleaned prices and how many rows each step touched; zero-range days are kept but
    counted, since stale index data shows up as High == Low.
    """
    ohlc = ['Open', 'High', 'Low', 'Close']
    report = {'rows': len(prices)}
    report['duplicate dates'] = int(prices.index.duplicated().sum())
    out = prices[~prices.index.duplicated(keep='last')].sort_index()
    bad = out[ohlc].isna().any(axis=1) | (out[ohlc] <= 0).any(axis=1)
    report['missing or non-positive'] = int(bad.sum())
    out = out[~bad].copy()
    high = out[ohlc].max(axis=1)
    low = out[ohlc].min(axis=1)
    # a relative tolerance, so floating-point rounding in adjusted prices is not counted as a repair
    widen = (high > out['High'] * (1 + 1e-9)) | (low < out['Low'] * (1 - 1e-9))
    report['high or low widened'] = int(widen.sum())
    out.loc[widen, 'High'] = high[widen]
    out.loc[widen, 'Low'] = low[widen]
    report['zero range kept'] = int((out['High'] == out['Low']).sum())
    return out, report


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
        # yfinance returns an empty frame on a failed download; never cache that as the data
        if df.empty:
            raise ValueError(f'download of {ticker} returned no rows')

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[['Open', 'High', 'Low', 'Close']]
    df = df.dropna()
    df.to_parquet(cache)
    return df


def build_features(prices: pd.DataFrame, variance: pd.Series | None = None) -> pd.DataFrame:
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


def range_vol_features(prices: pd.DataFrame, variance: pd.Series | None = None) -> pd.DataFrame:
    """
    The alert's features with Vol20 replaced by range-based EWMA volatility (overnight gap plus
    high-low range, lambda 0.94), all in %.
    """
    close = prices['Close']
    features = pd.DataFrame(
        {
            'Return': np.log(close).diff() * 100,
            'RangeVol': np.sqrt(parkinson_overnight(0.94)(prices)) * 100,
            'Range': np.log(prices['High'] / prices['Low']) * 100,
        }
    )
    return features.dropna()


def std_features(prices: pd.DataFrame, variance: pd.Series | None) -> pd.DataFrame:
    """
    Causal daily features standardised by the previous day's scale volatility: ZRet is the log
    return over it, ZRange the log of the log high-low range over it. Starts on the same date as
    build_features; zero-range days are dropped.
    """
    if variance is None:
        raise ValueError("std_features needs a scale's variance to standardise by; got None")
    close = prices['Close']
    r = np.log(close).diff()
    s_prev = np.sqrt(variance).shift(1)

    z_ret = r / s_prev
    z_range = np.log(np.log(prices['High'] / prices['Low']) / s_prev)
    df = pd.DataFrame({'ZRet': z_ret, 'ZRange': z_range})
    df = df.replace([np.inf, -np.inf], np.nan).iloc[20:].dropna()
    return df


FEATURE_SETS = {
    'current': FeatureSet(
        name='current',
        builder=build_features,
        columns=('Return', 'Vol20', 'Range'),
        rank_col='Vol20',
        ret_col='Return',
    ),
    'range_vol': FeatureSet(
        name='range_vol',
        builder=range_vol_features,
        columns=('Return', 'RangeVol', 'Range'),
        rank_col='RangeVol',
        ret_col='Return',
    ),
    'std': FeatureSet(
        name='std',
        builder=std_features,
        columns=('ZRet', 'ZRange'),
        rank_col='ZRange',
        ret_col='ZRet',
        scale=ewma(0.94),
    ),
}


def emissions(
    prices: pd.DataFrame, feature_set: FeatureSet = FEATURE_SETS['current']
) -> tuple[np.ndarray, pd.DatetimeIndex, pd.Series]:
    """
    Feature matrix X, its dates and next_day_ret, aligned so row i is known at the close of
    dates[i] and next_day_ret[i] is the simple return from close[i] to close[i+1].

    X's columns follow feature_set.columns in order; raises ValueError if the builder returns
    different columns.
    """
    close = prices['Close']
    df = feature_set.features(prices)
    if tuple(df.columns) != feature_set.columns:
        raise ValueError(
            f'{feature_set.name} has columns: {feature_set.columns}\n'
            f'But builder has columns: {tuple(df.columns)}'
        )
    # simple return, since the backtest compounds with (1 + r).cumprod()
    nxt = close.pct_change().shift(-1)
    combined = df.join(nxt.rename('next_ret')).dropna()
    X = combined[list(feature_set.columns)].to_numpy()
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
