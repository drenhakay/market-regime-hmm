"""
Forecasting members for the scoring harness, from the volatility-forecasting study that was closed
as a negative result. The crisis alert does not use them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone

from regime_hmm.data import FEATURE_SETS, FeatureSet
from regime_hmm.evaluate import garch_forecast, har_on_dates
from regime_hmm.model import RegimeHMM
from regime_hmm.rarv import rarv_forecast
from regime_hmm.scales import _parkinson_daily, ewma

Runner = Callable[[pd.DataFrame, pd.DatetimeIndex, int], pd.DataFrame]


@dataclass(frozen=True)
class Member:
    name: str
    run: Runner
    uses_seed: bool = False


def member(name: str, uses_seed: bool = False) -> Callable[[Runner], Member]:
    def wrap(run: Runner) -> Member:
        return Member(name=name, run=run, uses_seed=uses_seed)

    return wrap


def member_from_estimator(estimator: BaseEstimator, name: str) -> Member:
    uses_seed = 'seed' in estimator.get_params()

    def run(prices: pd.DataFrame, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
        starts = dates
        stops = [*dates[1:], None]
        blocks = []
        for start, stop in zip(starts, stops):
            est = clone(estimator)
            if uses_seed:
                est.set_params(seed=seed)

            history = prices if stop is None else prices[prices.index < stop]
            est.fit(prices[prices.index < start])
            fc = est.predict_variance(history)
            block = fc[fc.index >= start]
            blocks.append(block)
        return pd.concat(blocks)

    return Member(name=name, run=run, uses_seed=uses_seed)


def hmm_member(
    feature_set: FeatureSet = FEATURE_SETS['std'], n_states: int = 3, n_restarts: int = 8
) -> Member:
    if feature_set.scale is None:
        raise ValueError(
            f'hmm_member needs a feature set with a scale; {feature_set.name!r} has none'
        )
    model = RegimeHMM(feature_set, n_states=n_states, n_restarts=n_restarts)
    return member_from_estimator(
        model, name=f'hmm{n_states}_{feature_set.name}_{feature_set.scale.__name__}_r{n_restarts}'
    )


def ewma_member(lam: float = 0.94) -> Member:
    def run(prices: pd.DataFrame, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
        v1 = ewma(lam)(prices)
        v1 = v1[v1.index >= dates[0]]
        return v1.to_frame('v1')

    return Member(name=f'ewma_{lam}', run=run)


def garch_member() -> Member:
    def run(prices: pd.DataFrame, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
        v1 = garch_forecast(prices['Close'], refit_dates=dates)
        return v1.to_frame('v1')

    return Member(name='garch1,1', run=run)


def har_member(daily: Literal['returns', 'range'] = 'returns') -> Member:
    if daily not in ('returns', 'range'):
        raise ValueError(f"daily must be 'returns' or 'range'; got {daily!r}")

    def run(prices: pd.DataFrame, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
        r2 = np.log(prices['Close']).diff() ** 2
        target = r2.shift(-1)
        if daily == 'returns':
            x = r2
        else:
            x = _parkinson_daily(prices)

        v1 = har_on_dates(x, target=target, refit_dates=dates)
        return v1.to_frame('v1')

    return Member(name=f'har_{daily}', run=run)


def rarv_member(n_states: int = 3, n_restarts: int = 8, single_speed: bool = False) -> Member:
    def run(prices: pd.DataFrame, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
        template = (
            None
            if single_speed
            else RegimeHMM(FEATURE_SETS['std'], n_states=n_states, seed=seed, n_restarts=n_restarts)
        )
        return rarv_forecast(prices, refit_dates=dates, hmm=template, seed=seed).to_frame('v1')

    name = 'rarv_single_speed' if single_speed else f'rarv{n_states}_r{n_restarts}'
    return Member(name=name, run=run, uses_seed=not single_speed)


def ensemble_member(members: list[Member], weights: list[float] | None = None) -> Member:
    if len(members) < 2:
        raise ValueError('not enough members to create an ensemble')
    if weights is not None and len(members) != len(weights):
        raise ValueError(
            f"no of weights, {len(weights)}, doesn't match no of members, {len(members)}"
        )

    if weights is None:
        w = np.ones(len(members))
    else:
        w = np.array(weights, dtype=float)

    if (w <= 0).any():
        raise ValueError('weights have to be positive and non-zero.')

    uses_seed = any(m.uses_seed for m in members)
    name = 'ens_' + '+'.join(m.name for m in members)
    if weights is not None:
        name += '@' + ','.join(str(x) for x in weights)

    def run(prices: pd.DataFrame, dates: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
        forecasts = [m.run(prices, dates, seed)['v1'] for m in members]
        df = pd.concat(forecasts, axis=1, join='inner')
        # skipna=False: a member missing a value must leave the day missing, not shift the mean
        v1 = np.exp((np.log(df) * w).sum(axis=1, skipna=False) / w.sum())
        return v1.to_frame('v1')

    return Member(name=name, run=run, uses_seed=uses_seed)


BENCHMARKS = [ewma_member(), garch_member(), har_member('returns'), har_member('range')]
