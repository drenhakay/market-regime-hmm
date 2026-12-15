from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from regime_hmm.data import (
    FEATURE_SETS,
    FeatureSet,
    clean_ohlc,
    emissions,
    ewma_var,
    std_features,
)
from regime_hmm.simulate import regime_prices

TRANSMAT = [[0.98, 0.02], [0.05, 0.95]]
VOLS = [0.005, 0.02]
START_DATE = '2000-01-03'


@pytest.fixture(scope='module')
def prices() -> pd.DataFrame:
    # [0] keeps the prices; the true states are not needed for feature tests
    return regime_prices(TRANSMAT, VOLS, START_DATE, n_days=1500, seed=0)[0]


def test_feature_set_bad_column_raises() -> None:
    # the check runs on creation, so the builder is never called
    with pytest.raises(ValueError):
        FeatureSet('bad', std_features, ('a', 'b'), rank_col='c', ret_col='a')


def test_feature_set_indices() -> None:
    assert FEATURE_SETS['std'].rank_idx == 1
    assert FEATURE_SETS['std'].ret_idx == 0
    assert FEATURE_SETS['current'].rank_idx == 1
    assert FEATURE_SETS['current'].ret_idx == 0


def test_feature_set_frozen() -> None:
    with pytest.raises(FrozenInstanceError):
        FEATURE_SETS['std'].rank_col = 'ZRet'  # type: ignore[misc]


@pytest.mark.parametrize('name', ['current', 'std'])
def test_features_contract(prices: pd.DataFrame, name: str) -> None:
    fs = FEATURE_SETS[name]
    feats = fs.features(prices)
    assert isinstance(feats, pd.DataFrame)
    assert tuple(feats.columns) == fs.columns
    assert isinstance(feats.index, pd.DatetimeIndex)
    assert feats.index.is_monotonic_increasing and feats.index.is_unique
    assert np.isfinite(feats.to_numpy()).all()


@pytest.mark.parametrize('name', ['current', 'std'])
def test_emissions_contract(prices: pd.DataFrame, name: str) -> None:
    fs = FEATURE_SETS[name]
    X, dates, nxt = emissions(prices, fs)
    assert isinstance(X, np.ndarray)
    assert isinstance(dates, pd.DatetimeIndex)
    assert isinstance(nxt, pd.Series)
    assert X.shape == (len(dates), len(fs.columns))
    assert nxt.index.equals(dates)


def test_emissions_rejects_mismatch(prices: pd.DataFrame) -> None:
    # declared columns in the wrong order for what std_features returns
    swapped = FeatureSet('swapped', std_features, ('ZRange', 'ZRet'), 'ZRange', 'ZRet')
    with pytest.raises(ValueError):
        emissions(prices, swapped)


def test_std_features_no_lookahead(prices: pd.DataFrame) -> None:
    changed = prices.copy()
    cut = prices.index[1000]
    changed.loc[cut:, ['Open', 'High', 'Low', 'Close']] *= 1.5
    o_feats = FEATURE_SETS['std'].features(prices)
    c_feats = FEATURE_SETS['std'].features(changed)
    before = o_feats.index < cut
    assert np.allclose(o_feats[before], c_feats[before])
    assert not np.allclose(o_feats.loc[cut:], c_feats.loc[cut:])
    # on the cut day only the return moves; ZRange is divided by the previous day's vol, so it
    # is unchanged
    assert np.isclose(o_feats.loc[cut, 'ZRange'], c_feats.loc[cut, 'ZRange'])


def test_std_features_needs_a_scale(prices: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match='needs a scale'):
        std_features(prices, None)


def test_ewma_var_known_value() -> None:
    close = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range(START_DATE, periods=3))
    r1, r2 = np.log(1.1), np.log(0.9)
    e = ewma_var(close)
    # the first squared return seeds the average; then 0.94 old + 0.06 new
    assert np.isclose(e.iloc[1], r1**2)
    assert np.isclose(e.iloc[2], 0.94 * r1**2 + 0.06 * r2**2)


def test_clean_ohlc_rule() -> None:
    idx = pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-02', '2020-01-03', '2020-01-06'])
    prices = pd.DataFrame(
        {
            'Open': [100.0, 101.0, 101.5, np.nan, 99.0],
            'High': [101.0, 102.0, 102.0, 100.0, 98.0],  # last row: open above the high
            'Low': [99.0, 100.0, 100.0, 98.0, 97.0],
            'Close': [100.5, 101.5, 101.8, 99.0, 98.5],
        },
        index=idx,
    )
    clean, report = clean_ohlc(prices)
    assert report['duplicate dates'] == 1
    assert report['missing or non-positive'] == 1
    assert report['high or low widened'] == 1
    assert list(clean.index) == list(pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-06']))
    assert clean.loc['2020-01-02', 'Open'] == 101.5  # the later duplicate is kept
    assert clean.loc['2020-01-06', 'High'] == 99.0
    assert (clean['High'] >= clean[['Open', 'Close']].max(axis=1)).all()
