"""
Rival crisis detectors the alert is judged against. Each returns True on days it calls a crisis,
using data up to that day only, from the first refit date on (the alert's first day).

Threshold rules flag a day when a volatility measure is above a quantile of its own past values;
model rules fit a regime model walk-forward on the alert's refit dates.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from regime_hmm.data import FEATURE_SETS
from regime_hmm.evaluate import garch_forecast
from regime_hmm.events import threshold_states
from regime_hmm.scales import _parkinson_daily, ewma, parkinson

# grids traced for each family, so a rival is a speed versus false-alarm curve, not one point
QUANTILES = (0.80, 0.85, 0.90, 0.95, 0.975)
PENALTIES = (0.0, 5.0, 10.0, 20.0, 50.0)
# the past values a threshold needs before it can be used
MIN_PERIODS = 1000


def vol20(prices: pd.DataFrame) -> pd.Series:
    return np.log(prices['Close']).diff().rolling(20).std()


def parkinson_vol(prices: pd.DataFrame) -> pd.Series:
    return np.sqrt(_parkinson_daily(prices))


def ewma_vol(prices: pd.DataFrame) -> pd.Series:
    return np.sqrt(ewma(0.94)(prices))


def ewma_range_vol(prices: pd.DataFrame) -> pd.Series:
    # the smoothed version of the range rule, so the range family is not a single noisy day
    return np.sqrt(parkinson(0.94)(prices))


def gjr_vol(prices: pd.DataFrame, refit_dates: pd.DatetimeIndex) -> pd.Series:
    """
    GJR-GARCH(1,1) volatility forecast made at each close. From the first refit date it is the
    walk-forward forecast; before it, the first refit's parameters run over the earlier days, so
    the threshold has a history to start from. Every value is known by the first refit date.
    """
    close = prices['Close']
    r = 100 * np.log(close).diff().dropna()
    first = refit_dates[0]
    early = r[r.index < first]
    model = arch_model(early, mean='Zero', vol='GARCH', p=1, o=1, q=1)
    fitted = model.fit(disp='off')
    warm = model.forecast(fitted.params, horizon=1, start=early.index[0], reindex=False)
    variance = pd.concat([warm.variance['h.1'] / 1e4, garch_forecast(close, refit_dates, o=1)])
    return np.sqrt(variance)


def threshold_alert(measure: pd.Series, q: float, start: pd.Timestamp) -> pd.Series:
    """True when measure is above the q quantile of its earlier values, from start on."""
    alerts = threshold_states(measure.dropna(), q=q, min_periods=MIN_PERIODS)
    return alerts[alerts.index >= start]


def hamilton_prob(prices: pd.DataFrame, refit_dates: pd.DatetimeIndex) -> pd.Series:
    """
    Hamilton's two-regime model with switching mean and variance on daily % returns, refit on each
    refit date: the filtered probability of the high-variance regime, from the first refit on.
    """
    r = 100 * np.log(prices['Close']).diff().dropna()
    blocks = []
    for start, stop in zip(refit_dates, [*refit_dates[1:], None]):
        with warnings.catch_warnings():
            # statsmodels warns on slow EM convergence in calm samples; the fit still returns
            warnings.simplefilter('ignore')
            fitted = MarkovRegression(r[r.index < start], k_regimes=2, switching_variance=True).fit(
                disp=False
            )
        high = int(np.argmax([fitted.params['sigma2[0]'], fitted.params['sigma2[1]']]))
        hist = r if stop is None else r[r.index < stop]
        # same parameters run forward through the block: filtered, so day t uses data to t only
        probs = MarkovRegression(hist, k_regimes=2, switching_variance=True).filter(fitted.params)
        p_high = probs.filtered_marginal_probabilities[high]
        blocks.append(p_high[p_high.index >= start])
    return pd.concat(blocks)


def hamilton_alert(prices: pd.DataFrame, refit_dates: pd.DatetimeIndex) -> pd.Series:
    """True when the high-variance regime is the more likely one."""
    return hamilton_prob(prices, refit_dates) > 0.5


def jump_alert(prices: pd.DataFrame, refit_dates: pd.DatetimeIndex, penalty: float) -> pd.Series:
    """The statistical jump model on the alert's features, refit on the alert's schedule."""
    # imported here: jumpmodels is an optional install (pip install '.[jump]')
    from regime_hmm.jump import walk_forward_jump

    # features directly, not emissions: emissions drops the last day, which has no next return
    features = FEATURE_SETS['current'].features(prices)
    X, dates = features.to_numpy(), features.index
    t = dates.get_loc(refit_dates[0])
    step = dates.get_loc(refit_dates[1]) - t if len(refit_dates) > 1 else len(dates) - t
    frame = walk_forward_jump(X, dates, min_train=t, step=step, jump_penalty=penalty)
    return frame['alert']
