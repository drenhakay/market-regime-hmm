import numpy as np
import pandas as pd
import pytest

from regime_hmm.simulate import igarch_prices, ohlc_from_variance, regime_prices

TRANSMAT = [[0.98, 0.02], [0.05, 0.95]]
VOLS = [0.005, 0.02]
START_DATE = '2000-01-03'


@pytest.fixture(scope='module')
def regime_data() -> tuple[pd.DataFrame, pd.Series]:
    return regime_prices(transmat=TRANSMAT, vols=VOLS, start=START_DATE)


def test_ohlc_bounds(regime_data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = regime_data
    upper = prices[['Open', 'Close']].max(axis=1)
    lower = prices[['Open', 'Close']].min(axis=1)
    assert (prices['High'] >= upper).all()
    assert (prices['Low'] <= lower).all()


def test_regime_vols_match(regime_data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, states = regime_data
    r = np.log(prices['Close']).diff()
    for k, vol in enumerate(VOLS):
        realised = r[states == k].std()
        assert np.isclose(realised, vol, rtol=0.1), f'regime {k}: {realised} vs {vol}'


def test_same_seed_same_prices() -> None:
    p1, s1 = regime_prices(transmat=TRANSMAT, vols=VOLS, start=START_DATE, n_days=200, seed=1)
    p2, s2 = regime_prices(transmat=TRANSMAT, vols=VOLS, start=START_DATE, n_days=200, seed=1)
    assert p1.equals(p2)
    assert s1.equals(s2)


def test_bad_transmat_raises() -> None:
    bad = [[0.9, 0.2], [0.05, 0.95]]
    with pytest.raises(ValueError):
        regime_prices(bad, VOLS, START_DATE, n_days=10)


def test_shocks_shape_checked() -> None:
    dates = pd.bdate_range(START_DATE, periods=5)
    daily_var = pd.Series(1e-4, index=dates)
    with pytest.raises(ValueError):
        ohlc_from_variance(daily_var, shocks=np.zeros((5, 10)))


def test_igarch_returns_follow_variance() -> None:
    prices, var = igarch_prices(START_DATE, n_days=5000, seed=0)
    r = np.log(prices['Close']).diff()
    z = (r / np.sqrt(var)).dropna()
    assert np.isclose(z.std(), 1, rtol=0.05)


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_igarch_no_collapse(seed: int) -> None:
    _, var = igarch_prices(START_DATE, n_days=5000, seed=seed)
    assert np.isfinite(var).all()
    assert (var > 0).all()
    assert var.max() < 0.01
