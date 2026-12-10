import numpy as np
import pandas as pd
import pytest

from regime_hmm.data import ewma_var
from regime_hmm.scales import _smooth, ewma, parkinson, parkinson_overnight
from regime_hmm.simulate import regime_prices

START_DATE = '2000-01-03'
PRESETS = [ewma(0.94), parkinson(0.94), parkinson_overnight(0.94), parkinson(0.8)]


@pytest.fixture(scope='module')
def prices() -> pd.DataFrame:
    return regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], START_DATE, n_days=600)[0]


def test_ewma_matches_ewma_var(prices: pd.DataFrame) -> None:
    # the default scale must reproduce the EWMA every earlier result was built on
    pd.testing.assert_series_equal(ewma(0.94)(prices), ewma_var(prices['Close']), check_names=False)


def test_smooth_known_value() -> None:
    out = _smooth(pd.Series([np.nan, 0.0001, 0.0004]), lam=0.94)
    # the first real value seeds the average, then 0.94 old + 0.06 new
    assert np.isnan(out.iloc[0])
    assert np.allclose(out.iloc[1:], [0.0001, 0.94 * 0.0001 + 0.06 * 0.0004])


def test_parkinson_known_values() -> None:
    idx = pd.bdate_range(START_DATE, periods=2)
    px = pd.DataFrame(
        {
            'Open': [100.0, 101.0],
            'High': [101.0, 101.0],
            'Low': [99.0, 99.0],
            'Close': [100.0, 100.0],
        },
        index=idx,
    )
    range_var = np.log(101 / 99) ** 2 / (4 * np.log(2))
    gap_var = np.log(101 / 100) ** 2
    assert np.isclose(parkinson()(px).iloc[0], range_var)
    # the first day has no previous close, so the overnight version starts on day two
    over = parkinson_overnight()(px)
    assert np.isnan(over.iloc[0])
    assert np.isclose(over.iloc[1], gap_var + range_var)


@pytest.mark.parametrize('scale', PRESETS, ids=lambda s: s.__name__)
def test_preset_contract(prices: pd.DataFrame, scale) -> None:
    s = scale(prices)
    assert isinstance(s, pd.Series)
    assert s.index.equals(prices.index)
    valid = s.dropna()
    assert len(valid) >= len(prices) - 1  # at most the first day is missing
    assert np.isfinite(valid).all() and (valid > 0).all()


@pytest.mark.parametrize('scale', PRESETS, ids=lambda s: s.__name__)
def test_preset_is_causal(prices: pd.DataFrame, scale) -> None:
    # the value on day t must not change when later days are added
    part = scale(prices.iloc[:300])
    assert np.allclose(part, scale(prices).iloc[:300], equal_nan=True)


def test_preset_names() -> None:
    assert ewma(0.9).__name__ == 'ewma_0.9'
    assert parkinson().__name__ == 'parkinson_0.94'
    assert parkinson_overnight(0.8).__name__ == 'parkinson_overnight_0.8'
