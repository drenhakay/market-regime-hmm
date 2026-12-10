from __future__ import annotations

import numpy as np
import pandas as pd

from regime_hmm.backtest import days_per_year
from regime_hmm.data import (
    DATA_DIR,
    FEATURE_SETS,
    FeatureSet,
    clean_ticker,
    emissions,
    ewma_var,
    load_prices,
)
from regime_hmm.evaluate import forward_labels, har_forecast
from regime_hmm.members import Member
from regime_hmm.simulate import regime_prices

HORIZONS = (1, 5, 21)
KINDS = ('rel', 'abs')
# simulated market for check_member: calm and stressed regimes, both persistent
CHECK_TRANSMAT = [[0.98, 0.02], [0.05, 0.95]]
CHECK_VOLS = [0.005, 0.02]


def market_inputs(ticker: str, end: str | None = None, min_train: int = 1000) -> dict:
    """
    Everything needed to score a market, end is the last scoring date.
    """

    prices = load_prices(ticker)
    close = prices['Close']
    year = days_per_year(close.index)

    ewma = ewma_var(close)
    ewma88 = ewma_var(close, lam=0.88)
    har = {h: har_forecast(close, h=h) for h in HORIZONS}
    r2 = np.log(close).diff() ** 2
    base = {h: r2.rolling(h).sum().rolling(year).median() for h in HORIZONS}

    _, dates, _ = emissions(prices)
    dates = dates[min_train:]
    inputs = [ewma, ewma88, *har.values(), *base.values()]
    start = max([dates[0]] + [s.dropna().index[0] for s in inputs])

    if end is None:
        last = dates[-1]
    else:
        last = pd.Timestamp(end)

    dates = dates[(dates >= start) & (dates <= last)]

    assert all(np.isfinite(np.log(s.reindex(dates))).all() for s in inputs), 'gap in inputs'

    labels = {
        kind: forward_labels(close, h=5, target_rate=0.10, kind=kind, year=year)[0]
        for kind in KINDS
    }

    return {
        'close': close,
        'year': year,
        'dates': dates,
        'ewma': ewma,
        'ewma88': ewma88,
        'har': har,
        'base': base,
        'labels': labels,
    }


def forecasts(
    frame: pd.DataFrame, params: dict, ewma: pd.Series, ret_col: int, h: int = 5
) -> pd.DataFrame:
    """
    Variance forecasts at each close: v1 for next day, v{h} for the next h days.

    Only valid for feature sets whose ret_col is a return over the previous day's EWMA volatility
    """
    block = params['refit_date'].searchsorted(frame.index, side='right') - 1
    transition_matrix = params['transmat'][block]
    second_moment = (
        params['covars'][block][:, :, ret_col, ret_col] + params['means'][block][:, :, ret_col] ** 2
    )
    K = params['transmat'].shape[1]
    q = frame[[f'p{k}' for k in range(K)]].to_numpy()

    multipliers = []
    for _ in range(h):
        q = np.einsum('nk,nkl->nl', q, transition_matrix)
        multipliers.append((q * second_moment).sum(axis=1))

    ewma_now = ewma.reindex(frame.index).to_numpy()

    return pd.DataFrame(
        {
            'v1': ewma_now * multipliers[0],
            f'v{h}': ewma_now * np.sum(multipliers, axis=0),
        },
        index=frame.index,
    )


def refit_dates(
    prices: pd.DataFrame,
    feature_set: FeatureSet = FEATURE_SETS['std'],
    min_train: int = 1000,
    step: int = 21,
) -> pd.DatetimeIndex:
    dates = feature_set.features(prices).index
    return dates[min_train::step]


def _check_output(frame: pd.DataFrame, dates: pd.DatetimeIndex, name: str) -> None:
    """
    The rules every member's forecast frame must meet; raises ValueError naming the member.
    """
    if 'v1' not in frame.columns:
        raise ValueError(f'member {name!r}: output has no v1 column')
    if not (frame.index.is_monotonic_increasing and frame.index.is_unique):
        raise ValueError(f'member {name!r}: forecast dates are not increasing and unique')
    if frame.index[0] < dates[0]:
        raise ValueError(
            f'member {name!r}: first forecast {frame.index[0].date()} is before the '
            f'first refit date {dates[0].date()}'
        )
    # QLIKE takes log(v1), so a zero or negative forecast would break scoring later
    if not (np.isfinite(frame['v1']).all() and (frame['v1'] > 0).all()):
        raise ValueError(f'member {name!r}: some v1 forecasts are not finite and positive')


def run_member(
    member: Member,
    ticker: str,
    seed: int = 0,
    min_train: int = 1000,
    step: int = 21,
) -> pd.DataFrame:
    seed_tag = f'seed{seed}' if member.uses_seed else 'noseed'
    cache = (
        DATA_DIR
        / 'members'
        / f'{clean_ticker(ticker)}_{member.name}_{seed_tag}_{min_train}_{step}.parquet'
    )
    if cache.exists():
        return pd.read_parquet(cache)
    else:
        prices = load_prices(ticker)
        dates = refit_dates(prices, min_train=min_train, step=step)
        frame = member.run(prices, dates, seed)
        _check_output(frame, dates, member.name)
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cache)
        return frame


def check_member(
    member: Member,
    n_days: int = 1600,
    min_train: int = 1000,
    step: int = 200,
    seed: int = 0,
) -> None:
    prices = regime_prices(CHECK_TRANSMAT, CHECK_VOLS, '2000-01-03', n_days=n_days, seed=seed)[0]
    dates = refit_dates(prices, min_train=min_train, step=step)
    full = member.run(prices, dates, seed)
    _check_output(full, dates, member.name)
    full_v2 = member.run(prices, dates, seed)
    if not full_v2.equals(full):
        raise ValueError(
            f'member {member.name!r}: different output for the same seed, so results cannot be '
            'reproduced or cached'
        )
    i = prices.index.get_loc(dates[1])
    for cut in (i - 1, i, i + 2):
        short = prices.iloc[: cut + 1]
        short_dates = refit_dates(short, min_train=min_train, step=step)
        part = member.run(short, short_dates, seed)
        same = np.isclose(part, full.loc[part.index], rtol=1e-9).all(axis=1)
        if not same.all():
            first_bad = part.index[~same][0]
            raise ValueError(
                f'member {member.name!r} uses future data: its forecast for {first_bad.date()} '
                'changed when later prices were removed'
            )
