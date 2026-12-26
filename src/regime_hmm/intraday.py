"""
Binance intraday bars and daily features built from them, from an exploratory test of intraday
inputs. The crisis alert does not use them.
"""

from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from regime_hmm.data import DATA_DIR

KLINES_COLS = [
    'open_time',
    'open',
    'high',
    'low',
    'close',
    'volume',
    'close_time',
    'quote_volume',
    'trades',
    'taker_buy_base',
    'taker_buy_quote',
    'ignore',
]
KLINES_URL = (
    'https://data.binance.vision/data/spot/monthly/klines/{symbol}/{interval}/'
    '{symbol}-{interval}-{month}.zip'
)
# Binance interval -> pandas freq ('m' is month in pandas, so minutes need 'min')
PANDAS_FREQ = {'1m': '1min', '5m': '5min', '15m': '15min', '1h': '1h'}


def load_binance_klines(
    symbol: str = 'BTCUSDT', interval: str = '1h', start: str = '2017-08'
) -> pd.DataFrame:
    """
    Selected interval spot klines from Binance's free bulk archive, one zip per month from
    `start` to the most recent finished month. Bars are indexed by their UTC open time.

    Prints first and last bar date, duplicates dropped and missing bars, then caches the
    result to data/.
    """
    cache = DATA_DIR / f'{symbol}_{interval}.parquet'
    if cache.exists():
        return pd.read_parquet(cache)

    last_month = pd.Timestamp.today().to_period('M') - 1
    months = pd.period_range(start, last_month, freq='M')

    zip_dir = DATA_DIR / 'binance'
    zip_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for period in months:
        month = str(period)
        url = KLINES_URL.format(symbol=symbol, interval=interval, month=month)
        path = zip_dir / f'{symbol}-{interval}-{month}.zip'
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        paths.append(path)

    frames = []
    for path in paths:
        frames.append(pd.read_csv(path, header=None, names=KLINES_COLS))

    df = pd.concat(frames, ignore_index=True)

    micro_rows = df['open_time'] > 1e14
    df.loc[micro_rows, 'open_time'] = df.loc[micro_rows, 'open_time'] // 1000
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms', utc=True)

    df = (
        df[
            [
                'open_time',
                'open',
                'high',
                'low',
                'close',
                'volume',
                'quote_volume',
                'trades',
                'taker_buy_base',
                'taker_buy_quote',
            ]
        ]
        .set_index('open_time')
        .sort_index()
    )
    pre_dups = len(df)
    df = df[~df.index.duplicated()]
    dups = pre_dups - len(df)

    print(f'Start: {df.index[0]} \n END: {df.index[-1]}')
    print(f'{dups} duplicates dropped')

    full = pd.date_range(df.index[0], df.index[-1], freq=PANDAS_FREQ[interval])
    missing = full.difference(df.index)

    print(f'Number of missing bars: {len(missing)}')

    df.to_parquet(cache)
    return df


def daily_intraday_features(bars: pd.DataFrame) -> pd.DataFrame:
    """
    Daily features from intraday bars, one row per day.
    """
    r = (np.log(bars['close'])).diff() * 100
    days = bars.index.floor('D')
    volume = bars['volume'].groupby(days).sum()

    rvar = (r**2).groupby(days).sum()
    log_rv = 0.5 * np.log(rvar)

    bv = (r.abs() * r.abs().shift(1)).groupby(days).sum() * (np.pi / 2)
    log_bv = 0.5 * np.log(bv)
    jump_share = (rvar - bv).clip(lower=0) / rvar

    dv = (r.clip(upper=0) ** 2).groupby(days).sum()
    log_down = 0.5 * np.log(dv)
    down_share = dv / rvar

    window_no = bars.index.hour // 4
    vol_day_w = bars['volume'].groupby([days, window_no]).sum()
    vol_peak4h = vol_day_w.groupby(level=0).max() / volume

    sell_share = 1 - (bars['taker_buy_base'].groupby(days).sum() / volume)
    expected = pd.Timedelta('1D') / (bars.index[1] - bars.index[0])
    n_bars = bars['close'].groupby(days).size()

    df = pd.DataFrame(
        {
            'log_rv': log_rv,
            'log_bv': log_bv,
            'log_down': log_down,
            'jump_share': jump_share,
            'down_share': down_share,
            'vol_peak4h': vol_peak4h,
            'sell_share': sell_share,
            'n_bars': n_bars,
        }
    )
    df = df[df['n_bars'] >= 0.9 * expected]
    df.index = df.index.tz_localize(None)
    return df
