import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from regime_hmm import scorecard
from regime_hmm.data import FEATURE_SETS, ewma_var
from regime_hmm.members import (
    Member,
    ewma_member,
    garch_member,
    har_member,
    hmm_member,
    member,
    member_from_estimator,
    rarv_member,
)
from regime_hmm.model import RegimeHMM, walk_forward
from regime_hmm.scales import ewma
from regime_hmm.scorecard import check_member, refit_dates, run_member
from regime_hmm.simulate import regime_prices

MIN_TRAIN, STEP = 1000, 200


@pytest.fixture(scope='module')
def prices() -> pd.DataFrame:
    return regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1600)[0]


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch, tmp_path, prices: pd.DataFrame):
    # run_member reads simulated prices and caches into a temporary folder, never data/
    monkeypatch.setattr(scorecard, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(scorecard, 'load_prices', lambda ticker: prices)
    return tmp_path


def test_refit_dates_match_walk_forward(prices: pd.DataFrame) -> None:
    res = walk_forward(RegimeHMM(n_restarts=1), prices, min_train=MIN_TRAIN, step=STEP)
    assert refit_dates(prices, min_train=MIN_TRAIN, step=STEP).equals(res.refit_dates)


def test_member_decorator() -> None:
    @member(name='flat', uses_seed=True)
    def flat(prices, dates, seed):
        return pd.DataFrame({'v1': 1e-4}, index=prices.index)

    assert isinstance(flat, Member)
    assert flat.name == 'flat' and flat.uses_seed


@pytest.mark.parametrize('seed', [0, 3])
def test_estimator_member_matches_walk_forward(prices: pd.DataFrame, seed: int) -> None:
    dates = refit_dates(prices, min_train=MIN_TRAIN, step=STEP)
    out = member_from_estimator(RegimeHMM(n_restarts=1), 'hmm').run(prices, dates, seed)
    ref = walk_forward(RegimeHMM(n_restarts=1, seed=seed), prices, min_train=MIN_TRAIN, step=STEP)
    assert out.index.equals(ref.frame.index)
    assert np.allclose(out, ref.frame[['v1', 'v5', 'v21']], rtol=1e-9)


def test_estimator_without_seed_is_seedless() -> None:
    class NoSeed(BaseEstimator):
        def __init__(self, k: float = 1.0):
            self.k = k

    assert not member_from_estimator(NoSeed(), 'noseed').uses_seed
    assert member_from_estimator(RegimeHMM(), 'hmm').uses_seed


def test_hmm_member_names_and_scale_check() -> None:
    assert hmm_member().name == 'hmm3_std_ewma_0.94'
    assert hmm_member(n_states=2).name != hmm_member().name
    with pytest.raises(ValueError, match='needs a feature set with a scale'):
        hmm_member(FEATURE_SETS['current'])


def test_ewma_member_is_ewma_from_first_refit(prices: pd.DataFrame) -> None:
    dates = refit_dates(prices, min_train=MIN_TRAIN, step=STEP)
    out = ewma_member().run(prices, dates, 0)
    assert list(out.columns) == ['v1'] and out.index[0] == dates[0]
    assert np.allclose(out['v1'], ewma_var(prices['Close']).loc[out.index])


def test_run_member_caches(sandbox) -> None:
    calls = []

    @member(name='counted')
    def counted(prices, dates, seed):
        calls.append(seed)
        return pd.DataFrame({'v1': 1e-4}, index=prices.index[prices.index >= dates[0]])

    a = run_member(counted, 'X', seed=0, min_train=MIN_TRAIN, step=STEP)
    # a seedless member is computed once and read back for any seed
    b = run_member(counted, 'X', seed=7, min_train=MIN_TRAIN, step=STEP)
    assert calls == [0] and a.equals(b)
    assert [f.name for f in (sandbox / 'members').iterdir()] == [
        f'X_counted_noseed_{MIN_TRAIN}_{STEP}.parquet'
    ]


def test_run_member_caches_each_seed(sandbox) -> None:
    @member(name='seeded', uses_seed=True)
    def seeded(prices, dates, seed):
        return pd.DataFrame({'v1': 1e-4 * (seed + 1)}, index=prices.index[prices.index >= dates[0]])

    a = run_member(seeded, 'X', seed=0, min_train=MIN_TRAIN, step=STEP)
    b = run_member(seeded, 'X', seed=1, min_train=MIN_TRAIN, step=STEP)
    assert not a.equals(b)
    assert len(list((sandbox / 'members').iterdir())) == 2


def _bad_no_v1(prices, dates, seed):
    return pd.DataFrame({'var': 1e-4}, index=prices.index[prices.index >= dates[0]])


def _bad_negative(prices, dates, seed):
    return pd.DataFrame({'v1': -1e-4}, index=prices.index[prices.index >= dates[0]])


def _bad_early(prices, dates, seed):
    return pd.DataFrame({'v1': 1e-4}, index=prices.index)


def _bad_duplicate(prices, dates, seed):
    idx = prices.index[prices.index >= dates[0]]
    return pd.DataFrame({'v1': 1e-4}, index=idx.append(idx[-1:]))


@pytest.mark.parametrize(
    ('run', 'message'),
    [
        (_bad_no_v1, 'no v1 column'),
        (_bad_negative, 'not finite and positive'),
        (_bad_early, 'before the first refit date'),
        (_bad_duplicate, 'not increasing and unique'),
    ],
)
def test_run_member_rejects_bad_output(sandbox, run, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run_member(Member('bad', run), 'X', min_train=MIN_TRAIN, step=STEP)
    # a rejected frame never reaches the cache
    assert not (sandbox / 'members').exists() or not any((sandbox / 'members').iterdir())


@member(name='peeks_tomorrow')
def _peeks_tomorrow(prices, dates, seed):
    # tomorrow's EWMA contains tomorrow's return
    v = ewma()(prices).shift(-1).ffill()
    return v[v.index >= dates[0]].to_frame('v1')


@member(name='unseeded', uses_seed=True)
def _unseeded(prices, dates, seed):
    v = ewma()(prices) * (1 + np.random.default_rng().random(len(prices)))
    return v[v.index >= dates[0]].to_frame('v1')


def _trains_past_refit(prices, dates, seed):
    # each block's model also sees the 5 days after its refit date
    blocks = []
    for start, stop in zip(dates, [*dates[1:], None]):
        est = RegimeHMM(n_restarts=1, seed=seed).fit(prices.iloc[: prices.index.get_loc(start) + 5])
        fc = est.predict_variance(prices if stop is None else prices[prices.index < stop])
        blocks.append(fc[fc.index >= start])
    return pd.concat(blocks)


@pytest.mark.parametrize(
    'honest',
    [
        ewma_member(),
        garch_member(),
        har_member('returns'),
        har_member('range'),
        rarv_member(single_speed=True),
        rarv_member(n_restarts=1),
        member_from_estimator(RegimeHMM(n_restarts=1), 'hmm'),
    ],
)
def test_check_member_passes_honest_members(honest: Member) -> None:
    check_member(honest)


@pytest.mark.parametrize(
    ('bad', 'message'),
    [
        (_peeks_tomorrow, 'uses future data'),
        (Member('trains_past_refit', _trains_past_refit, uses_seed=True), 'uses future data'),
        (_unseeded, 'different output for the same seed'),
        (Member('bad_format', _bad_negative), 'not finite and positive'),
    ],
)
def test_check_member_rejects(bad: Member, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_member(bad)


def test_har_member_names_and_bad_input() -> None:
    # each input gets its own name, so the two versions never share a cache file
    assert har_member('returns').name != har_member('range').name
    with pytest.raises(ValueError, match="'returns' or 'range'"):
        har_member('ranges')  # type: ignore[arg-type]
