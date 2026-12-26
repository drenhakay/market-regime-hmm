import copy

import numpy as np
import pandas as pd
import pytest
from hmmlearn.hmm import GaussianHMM
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import regime_hmm.model as model_mod
from regime_hmm.backtest import _filtered_probs, walk_forward_states
from regime_hmm.data import (
    DATA_DIR,
    FEATURE_SETS,
    FeatureSet,
    emissions,
    ewma_var,
    load_prices,
    std_features,
)
from regime_hmm.model import RegimeHMM, WalkForwardResult, walk_forward
from regime_hmm.scales import ewma, parkinson, parkinson_overnight
from regime_hmm.scorecard import forecasts
from regime_hmm.simulate import regime_prices

STD = FEATURE_SETS['std']

TRANSMAT = [[0.98, 0.02], [0.05, 0.95]]
VOLS = [0.005, 0.02]
START_DATE = '2000-01-03'


def raw_features(prices: pd.DataFrame, variance: pd.Series | None = None) -> pd.DataFrame:
    # unstandardised log return and log range: their levels differ by regime, so the
    # fitted states can be compared with the true ones
    log_range = np.log(np.log(prices['High'] / prices['Low']))
    return pd.DataFrame({'Ret': np.log(prices['Close']).diff(), 'LogRange': log_range}).dropna()


RAW = FeatureSet('raw', raw_features, ('Ret', 'LogRange'), rank_col='LogRange', ret_col='Ret')


@pytest.fixture(scope='module')
def data() -> tuple[pd.DataFrame, pd.Series]:
    return regime_prices(TRANSMAT, VOLS, START_DATE, n_days=3000, seed=0)


@pytest.fixture(scope='module')
def fitted(data: tuple[pd.DataFrame, pd.Series]) -> RegimeHMM:
    prices, _ = data
    return RegimeHMM(STD, n_restarts=2).fit(prices.iloc[:2000])


def test_fit_contract(fitted: RegimeHMM, data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    model = RegimeHMM(STD, n_restarts=1)
    assert model.fit(prices.iloc[:600]) is model
    K, d = fitted.n_states, len(fitted.feature_set.columns)
    assert fitted.transmat_.shape == (K, K)
    assert np.allclose(fitted.transmat_.sum(axis=1), 1)
    assert fitted.means_.shape == (K, d)
    assert fitted.covars_.shape == (K, d, d)
    assert np.isclose(fitted.startprob_.sum(), 1)
    # states are ranked: the rank column's means increase from calmest to most stressed
    assert np.all(np.diff(fitted.means_[:, fitted.feature_set.rank_idx]) > 0)


def test_predict_proba_contract(fitted: RegimeHMM, data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    probs = fitted.predict_proba(prices)
    assert list(probs.columns) == [f'p{k}' for k in range(fitted.n_states)]
    assert probs.index.equals(fitted.feature_set.features(prices).index)
    assert ((probs >= 0) & (probs <= 1)).all().all()
    assert np.allclose(probs.sum(axis=1), 1)


def test_predict_proba_no_lookahead(
    fitted: RegimeHMM, data: tuple[pd.DataFrame, pd.Series]
) -> None:
    prices, _ = data
    full = fitted.predict_proba(prices)
    part = fitted.predict_proba(prices.iloc[:2500])
    # adding later days must not change any earlier probability
    assert np.allclose(part, full.loc[part.index])


def test_horizon_reaches_stationary(
    fitted: RegimeHMM, data: tuple[pd.DataFrame, pd.Series]
) -> None:
    prices, _ = data
    far = fitted.predict_proba(prices, horizon=500)
    # stationary distribution: left eigenvector of the transition matrix for eigenvalue 1
    vals, vecs = np.linalg.eig(fitted.transmat_.T)
    pi = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    pi = pi / pi.sum()
    assert np.allclose(far.to_numpy(), pi, atol=1e-6)


@pytest.mark.parametrize('horizons', [(1,), (1, 5, 21), (5, 21)])
def test_predict_variance_contract(
    fitted: RegimeHMM, data: tuple[pd.DataFrame, pd.Series], horizons: tuple[int, ...]
) -> None:
    prices, _ = data
    fc = fitted.predict_variance(prices, horizons)
    assert list(fc.columns) == [f'v{h}' for h in horizons]
    assert fc.index.equals(fitted.predict_proba(prices).index)
    assert np.isfinite(fc.to_numpy()).all()
    assert (fc > 0).all().all()


def test_predict_variance_formula(fitted: RegimeHMM, data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    fc = fitted.predict_variance(prices, (1, 5))
    r = fitted.feature_set.ret_idx
    zret_sq = fitted.covars_[:, r, r] + fitted.means_[:, r] ** 2
    ewma = ewma_var(prices['Close']).reindex(fc.index).to_numpy()
    # rebuilt independently from predict_proba's horizon steps
    steps = [fitted.predict_proba(prices, horizon=h).to_numpy() @ zret_sq for h in range(1, 6)]
    assert np.allclose(fc['v1'], ewma * steps[0])
    assert np.allclose(fc['v5'], ewma * np.sum(steps, axis=0))


@pytest.mark.parametrize('perm', [(1, 2, 0), (2, 0, 1), (0, 2, 1)])
def test_label_switching_invariance(
    fitted: RegimeHMM,
    data: tuple[pd.DataFrame, pd.Series],
    perm: tuple[int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices, _ = data
    # EM can return the states in any order; hand fit() a relabelled copy of the same HMM
    p = np.array(perm)
    shuffled = copy.deepcopy(fitted.hmm_)
    shuffled.startprob_ = fitted.hmm_.startprob_[p]
    shuffled.transmat_ = fitted.hmm_.transmat_[np.ix_(p, p)]
    shuffled.means_ = fitted.hmm_.means_[p]
    shuffled.covars_ = fitted.hmm_.covars_[p]
    monkeypatch.setattr(model_mod, 'fit_hmm', lambda *args, **kwargs: shuffled)
    other = RegimeHMM(STD, n_restarts=2).fit(prices.iloc[:2000])
    # ranking must undo the relabelling exactly, so every output is unchanged
    assert np.allclose(other.predict_proba(prices), fitted.predict_proba(prices), atol=1e-12)
    assert np.allclose(other.predict_variance(prices), fitted.predict_variance(prices), rtol=1e-12)


def test_filter_matches_hmmlearn() -> None:
    # hand-built HMM with an asymmetric transition matrix, so a transposed filter would differ
    m = GaussianHMM(n_components=3, covariance_type='full')
    m.startprob_ = np.array([0.6, 0.3, 0.1])
    m.transmat_ = np.array([[0.90, 0.08, 0.02], [0.30, 0.50, 0.20], [0.05, 0.25, 0.70]])
    m.means_ = np.array([[0.0, -0.5], [0.3, 0.2], [-0.5, 0.6]])
    m.covars_ = np.array([np.diag([0.3, 0.2]), np.diag([1.0, 0.3]), np.diag([2.0, 0.4])])
    X, _ = m.sample(600, random_state=1)
    filtered = _filtered_probs(m, X, 0)
    # hmmlearn's smoothed probability of the last row of X[:t+1] is the filtered one at t
    for t in [0, 1, 17, 299, 599]:
        assert np.allclose(filtered[t], m.predict_proba(X[: t + 1])[-1], atol=1e-10)


PARKINSON_STD = FeatureSet(
    'std_parkinson', std_features, ('ZRet', 'ZRange'), 'ZRange', 'ZRet', scale=parkinson()
)


def test_custom_scale_drives_features_and_forecast(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    variance = parkinson()(prices)
    feats = PARKINSON_STD.features(prices)
    # features are standardised by yesterday's value of the chosen scale, not EWMA
    expected_zret = np.log(prices['Close']).diff() / np.sqrt(variance).shift(1)
    assert np.allclose(feats['ZRet'], expected_zret.loc[feats.index])
    model = RegimeHMM(feature_set=PARKINSON_STD, n_restarts=1).fit(prices.iloc[:2000])
    fc = model.predict_variance(prices, (1,))
    r = PARKINSON_STD.ret_idx
    zret_sq = model.covars_[:, r, r] + model.means_[:, r] ** 2
    step = model.predict_proba(prices, horizon=1).to_numpy() @ zret_sq
    # and the forecast multiplies by today's value of the same scale
    assert np.allclose(fc['v1'], variance.reindex(fc.index) * step)


@pytest.mark.parametrize(
    'scale', [ewma(), parkinson(), parkinson_overnight()], ids=lambda s: s.__name__
)
def test_power_transform_scales_variance(data: tuple[pd.DataFrame, pd.Series], scale) -> None:
    prices, _ = data
    fs = FeatureSet('power', std_features, ('ZRet', 'ZRange'), 'ZRange', 'ZRet', scale=scale)
    model = RegimeHMM(feature_set=fs, n_restarts=1).fit(prices.iloc[:2000])
    k = 1.7
    # prices ** k multiplies every log return, log range and gap by k: standardised features
    # are unchanged and every variance scales by k^2
    assert np.allclose(model.predict_proba(prices**k), model.predict_proba(prices))
    assert np.allclose(model.predict_variance(prices**k), model.predict_variance(prices) * k**2)


def test_one_state_model_is_scaled_ewma(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    model = RegimeHMM(STD, n_states=1, n_restarts=1).fit(prices.iloc[:2000])
    z = model.feature_set.features(prices.iloc[:2000])['ZRet']
    c = model.covars_[0, 0, 0] + model.means_[0, 0] ** 2
    # one state: E[ZRet^2] is the training mean of ZRet^2, up to hmmlearn's min_covar (1e-3)
    assert np.isclose(c, (z**2).mean(), atol=2e-3)
    fc = model.predict_variance(prices, (1, 5))
    ewma = ewma_var(prices['Close']).reindex(fc.index)
    # with nothing to switch between, v1 is a constant times EWMA and v_h is h times v1
    assert np.allclose(fc['v1'], c * ewma)
    assert np.allclose(fc['v5'], 5 * fc['v1'])


def test_unfitted_raises(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    with pytest.raises(NotFittedError):
        RegimeHMM(STD).predict_proba(prices)


def test_unstandardised_features_cannot_forecast_variance(
    data: tuple[pd.DataFrame, pd.Series],
) -> None:
    prices, _ = data
    model = RegimeHMM(feature_set=FEATURE_SETS['current'], n_restarts=1).fit(prices.iloc[:1200])
    model.predict_proba(prices)  # state probabilities are still fine
    with pytest.raises(ValueError, match='not standardised'):
        model.predict_variance(prices)


def test_bad_horizons_raise(fitted: RegimeHMM, data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    with pytest.raises(ValueError):
        fitted.predict_proba(prices, horizon=-1)
    with pytest.raises(ValueError):
        fitted.predict_variance(prices, horizons=(0, 5))


@pytest.mark.parametrize(
    ('min_train', 'step'),
    [(1000, 0), (1000, -5), (5000, 21)],  # step never advances; more training rows than data
)
def test_walk_forward_bad_arguments_raise(
    data: tuple[pd.DataFrame, pd.Series], min_train: int, step: int
) -> None:
    prices, _ = data
    with pytest.raises(ValueError):
        walk_forward(RegimeHMM(STD, n_restarts=1), prices, min_train=min_train, step=step)


def test_clone_is_unfitted(fitted: RegimeHMM) -> None:
    copy = clone(fitted)
    assert copy.get_params() == fitted.get_params()
    assert not hasattr(copy, 'means_')


def test_regime_recovery(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, states = data
    model = RegimeHMM(feature_set=RAW, n_states=2, n_restarts=2).fit(prices)
    probs = model.predict_proba(prices)
    guessed = probs.to_numpy().argmax(axis=1)
    accuracy = (guessed == states.reindex(probs.index).to_numpy()).mean()
    assert accuracy > 0.95
    # the fitted return vol and stay probability of each state match the truth
    assert np.allclose(np.sqrt(model.covars_[:, 0, 0]), VOLS, rtol=0.15)
    assert np.allclose(np.diag(model.transmat_), np.diag(TRANSMAT), atol=0.02)


def test_walk_forward_contract(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    res = walk_forward(RegimeHMM(STD, n_restarts=1), prices.iloc[:1600], min_train=1000, step=200)
    assert isinstance(res, WalkForwardResult)
    assert list(res.frame.columns) == ['p0', 'p1', 'p2', 'v1', 'v5', 'v21']
    assert res.frame.index.is_monotonic_increasing and res.frame.index.is_unique
    assert len(res.models) == len(res.refit_dates)
    assert res.refit_dates.is_monotonic_increasing
    assert res.refit_dates.isin(res.frame.index).all()
    assert res.frame.index[0] == res.refit_dates[0]
    assert np.allclose(res.frame[['p0', 'p1', 'p2']].sum(axis=1), 1)


def test_walk_forward_no_lookahead(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    prices = prices.iloc[:1600]
    changed = prices.copy()
    cut = prices.index[1450]
    changed.loc[cut:, ['Open', 'High', 'Low', 'Close']] *= 1.5
    a = walk_forward(RegimeHMM(STD, n_restarts=1), prices, min_train=1000, step=200).frame
    b = walk_forward(RegimeHMM(STD, n_restarts=1), changed, min_train=1000, step=200).frame
    before = a.index < cut
    # forecasts made before the change are untouched; tolerance covers float noise in the fits
    assert np.allclose(a[before], b[before], rtol=1e-8, atol=1e-10)
    assert not np.allclose(a.loc[cut:], b.loc[cut:])


def test_each_block_trained_before_its_refit(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    prices = prices.iloc[:1600]
    res = walk_forward(RegimeHMM(STD, n_restarts=1), prices, min_train=1000, step=200)
    for k in [0, len(res.models) - 1]:
        refit = res.refit_dates[k]
        # a fresh fit on everything strictly before the refit date must give the same model
        ref = RegimeHMM(STD, n_restarts=1).fit(prices.loc[prices.index < refit])
        assert np.allclose(res.models[k].means_, ref.means_)
        assert np.allclose(res.models[k].transmat_, ref.transmat_)


def test_walk_forward_prefix_invariance(data: tuple[pd.DataFrame, pd.Series]) -> None:
    prices, _ = data
    prices = prices.iloc[:1600]
    full = walk_forward(RegimeHMM(STD, n_restarts=1), prices, min_train=1000, step=200)
    for refit in full.refit_dates[1:3]:
        i = prices.index.get_loc(refit)
        # stop the history just before, on and just after a refit date: earlier rows must not move
        for cut in (i - 1, i, i + 2):
            part = walk_forward(
                RegimeHMM(STD, n_restarts=1), prices.iloc[: cut + 1], min_train=1000, step=200
            ).frame
            assert np.allclose(part, full.frame.loc[part.index], rtol=1e-9, atol=1e-12)


@pytest.mark.slow
def test_walk_forward_matches_legacy() -> None:
    if not (DATA_DIR / 'BTC-USD.parquet').exists():
        pytest.skip('needs the cached BTC-USD prices in data/')
    prices = load_prices('BTC-USD')
    new = walk_forward(RegimeHMM(STD, seed=0), prices)
    # the original walk-forward and forecast code that the earlier results were scored on
    X, dates, _ = emissions(prices, FEATURE_SETS['std'])
    old, params = walk_forward_states(X, dates, seed=0, rank_col=1, ret_col=0, return_params=True)
    old_fc = forecasts(old, params, ewma_var(prices['Close']), ret_col=0, h=5)
    shared = old.index
    assert new.refit_dates.equals(params['refit_date'])
    assert np.allclose(
        new.frame.loc[shared, ['p0', 'p1', 'p2']], old[['p0', 'p1', 'p2']], atol=1e-8
    )
    assert np.allclose(new.frame.loc[shared, ['v1', 'v5']], old_fc[['v1', 'v5']], rtol=1e-8)


def test_walk_forward_without_a_scale_gives_probabilities_only(
    data: tuple[pd.DataFrame, pd.Series],
) -> None:
    # the regime alert's feature set has no scale, so there is nothing to forecast variance with
    prices, _ = data
    res = walk_forward(
        RegimeHMM(FEATURE_SETS['current'], n_restarts=1), prices, min_train=1000, step=200
    )
    assert list(res.frame.columns) == ['p0', 'p1', 'p2']
    assert np.allclose(res.frame.sum(axis=1), 1)
