"""
The crisis alert: a 3-state Gaussian HMM on daily return, 20-day volatility and range, refit
every 21 rows on an expanding window. The alert is on when the highest-volatility state is the
most likely one. Every setting is frozen as published on 13 November 2026.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from regime_hmm.data import FEATURE_SETS, FeatureSet
from regime_hmm.events import recalibrate, seed_scorecard, vol_episodes
from regime_hmm.model import RegimeHMM, walk_forward
from regime_hmm.scorecard import CHECK_TRANSMAT, CHECK_VOLS, _with_gaps
from regime_hmm.simulate import regime_prices

FEATURES = FEATURE_SETS['current']
# the one preregistered challenger: Vol20 replaced by range-based EWMA volatility
CHALLENGER = FEATURE_SETS['range_vol']
N_STATES = 3
MIN_TRAIN = 1000
STEP = 21
N_RESTARTS = 8
SEEDS = (0, 8, 16, 24, 32)
# the calibration map is learned on walk-forward days before this date and applied from it on
CALIBRATION_START = pd.Timestamp('2019-01-01')


def alert_model(seed: int = 0, features: FeatureSet = FEATURES) -> RegimeHMM:
    return RegimeHMM(features, n_states=N_STATES, seed=seed, n_restarts=N_RESTARTS)


def run_alert(
    prices: pd.DataFrame,
    seed: int = 0,
    min_train: int = MIN_TRAIN,
    step: int = STEP,
    features: FeatureSet = FEATURES,
) -> pd.DataFrame:
    """
    Walk-forward state probabilities p0 (calmest) to p2, P(crisis) and the True/False alert, one
    row per day from the first refit. min_train and step exist for fast tests only; the alert
    is defined with the frozen values.
    """
    frame = walk_forward(alert_model(seed, features), prices, min_train=min_train, step=step).frame
    out = frame[[f'p{k}' for k in range(N_STATES)]].copy()
    out['p_crisis'] = out[f'p{N_STATES - 1}']
    out['alert'] = out.to_numpy()[:, :N_STATES].argmax(axis=1) == N_STATES - 1
    return out


def calibrated_p_crisis(
    p_crisis: pd.Series, prices: pd.DataFrame, start: pd.Timestamp = CALIBRATION_START
) -> pd.Series:
    """
    P(crisis) mapped to the observed share of benchmark episode days by an isotonic fit on the
    days before start, returned for the days from start on. The map is increasing, so it never
    reorders days and the alert is unchanged.
    """
    fit = p_crisis.index < start
    if not fit.any() or fit.all():
        raise ValueError(f'calibration needs days both before and after {start.date()}')
    # the benchmark's threshold is a quantile of its whole input, so the training labels are
    # built from prices before start only; otherwise later crises would shape earlier labels
    bench = vol_episodes(prices[prices.index < start])
    outcome = bench.reindex(p_crisis.index[fit]).astype(float)
    return recalibrate(p_crisis[fit], outcome, p_crisis[~fit])


def score(alerts: dict[int, pd.Series], bench: pd.Series, start=None, end=None) -> pd.DataFrame:
    """
    Scorecard per seed (missed episodes, median entry lag, false alarms and false-alarm days per
    year, flips, crisis share) plus range and mean rows, for any detector's True/False alerts.
    """
    table, _, _ = seed_scorecard(alerts, bench, start=start, end=end)
    return table


def check_causal(
    run: Callable[[pd.DataFrame], pd.DataFrame],
    n_days: int = 1600,
    min_train: int = 1000,
    step: int = 200,
    seed: int = 0,
) -> None:
    """
    Raise if run(prices) is not causal: on simulated prices with overnight gaps, every row it
    returns must stay the same when the later prices are removed, at cuts around the second
    refit date. run must refit on the min_train and step given here.
    """
    prices = _with_gaps(
        regime_prices(CHECK_TRANSMAT, CHECK_VOLS, '2000-01-03', n_days=n_days, seed=seed)[0], seed
    )
    full = run(prices)
    i = prices.index.get_loc(full.index[0]) + step  # second refit date
    for cut in (i - 1, i, i + 2):
        part = run(prices.iloc[: cut + 1])
        old = full.loc[part.index]
        # compare as floats so the True/False alert column is checked too; atol=0 so tiny
        # probability leaks are not hidden
        same = np.isclose(part.astype(float), old.astype(float), rtol=1e-9, atol=0).all(axis=1)
        if not same.all():
            raise ValueError(
                f'uses future data: its output for {part.index[~same][0].date()} changed when '
                'later prices were removed'
            )
