import numpy as np
import pandas as pd
import pytest

from regime_hmm.alert import check_causal
from regime_hmm.comparators import (
    ewma_range_vol,
    ewma_vol,
    gjr_vol,
    hamilton_alert,
    hamilton_prob,
    jump_alert,
    parkinson_vol,
    threshold_alert,
    vol20,
)
from regime_hmm.data import FEATURE_SETS
from regime_hmm.scorecard import refit_dates
from regime_hmm.simulate import regime_prices

STEP = 200


def _dates(prices: pd.DataFrame) -> pd.DatetimeIndex:
    # the alert's schedule: its own features, first refit after 1000 rows
    return refit_dates(prices, FEATURE_SETS['current'], min_train=1000, step=STEP)


def _frame(alerts: pd.Series) -> pd.DataFrame:
    return alerts.to_frame('alert')


# the measures and probabilities are checked as numbers: a small leak rarely flips a True/False
# alert on simulated regimes, but it always moves the number underneath
@pytest.mark.parametrize('measure', [vol20, parkinson_vol, ewma_vol, ewma_range_vol])
def test_threshold_measures_are_causal(measure) -> None:
    check_causal(lambda p: measure(p).dropna().to_frame('m'))


def test_gjr_measure_is_causal() -> None:
    # checked from the first refit on: earlier values are a warm-up for the threshold, all
    # computed with the first refit's parameters, so they are known by that date
    check_causal(lambda p: gjr_vol(p, _dates(p)).loc[_dates(p)[0] :].to_frame('m'))


def test_hamilton_probability_is_causal() -> None:
    check_causal(lambda p: hamilton_prob(p, _dates(p)).to_frame('p'))


def test_threshold_uses_only_earlier_values() -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range('2000-01-03', periods=1600)
    m = pd.Series(rng.lognormal(size=len(idx)), index=idx)
    spiked = m.copy()
    spiked.iloc[-100:] *= 100  # huge later values would move a full-sample quantile
    a, b = threshold_alert(m, 0.9, idx[1100]), threshold_alert(spiked, 0.9, idx[1100])
    assert a.iloc[:-100].equals(b.iloc[:-100])


def test_jump_model_is_causal() -> None:
    pytest.importorskip('jumpmodels')
    check_causal(lambda p: _frame(jump_alert(p, _dates(p), penalty=5.0)))


@pytest.fixture(scope='module')
def prices() -> pd.DataFrame:
    return regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1600, 2)[0]


def test_alerts_start_on_the_first_refit_date(prices: pd.DataFrame) -> None:
    dates = _dates(prices)
    for alerts in (
        threshold_alert(ewma_vol(prices), 0.9, dates[0]),
        threshold_alert(gjr_vol(prices, dates), 0.9, dates[0]),
        hamilton_alert(prices, dates),
    ):
        assert alerts.index[0] == dates[0]
        assert alerts.index[-1] == prices.index[-1]
        assert alerts.dtype == bool


def test_higher_quantile_flags_fewer_days(prices: pd.DataFrame) -> None:
    start = _dates(prices)[0]
    shares = [threshold_alert(ewma_vol(prices), q, start).mean() for q in (0.8, 0.9, 0.975)]
    assert shares[0] > shares[1] > shares[2]


def test_hamilton_flags_the_volatile_regime() -> None:
    # simulated with a known volatile regime: the alert should be on mostly in that regime
    prices, states = regime_prices(
        [[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1600, 3
    )
    alerts = hamilton_alert(prices, _dates(prices))
    truth = states.reindex(alerts.index) == 1
    assert (alerts == truth).mean() > 0.9
