# Value checks: each member and the DM test must equal a calculation done by hand here, on
# simulated prices given real overnight gaps (the simulator opens each day at the previous
# close). Format and lookahead are covered by check_member; these catch wrong numbers.
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from sklearn.base import BaseEstimator

from regime_hmm import rarv
from regime_hmm.data import FEATURE_SETS
from regime_hmm.evaluate import dm_test, garch_forecast, har_on_dates
from regime_hmm.members import garch_member, har_member
from regime_hmm.scorecard import refit_dates
from regime_hmm.simulate import regime_prices

STEP = 200


@pytest.fixture(scope='module')
def gapped() -> pd.DataFrame:
    px = regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1500, 4)[0].copy()
    rng = np.random.default_rng(4)
    # overnight gap: shift each open away from the previous close, then widen High/Low to bound it
    px['Open'] = px['Open'] * np.exp(rng.normal(0, 0.003, len(px)))
    px['High'] = px[['High', 'Open', 'Close']].max(axis=1)
    px['Low'] = px[['Low', 'Open', 'Close']].min(axis=1)
    return px


def _hand_P(px: pd.DataFrame) -> pd.Series:
    gap = np.log(px['Open'] / px['Close'].shift(1)) ** 2
    return gap + np.log(px['High'] / px['Low']) ** 2 / (4 * np.log(2))


def test_har_members_are_ols_on_tomorrows_square(gapped: pd.DataFrame) -> None:
    dates = refit_dates(gapped, step=STEP)
    r2 = np.log(gapped['Close']).diff() ** 2
    park = np.log(gapped['High'] / gapped['Low']) ** 2 / (4 * np.log(2))
    for daily, x in (('returns', r2), ('range', park)):
        got = har_member(daily).run(gapped, dates, 0)['v1']
        want = har_on_dates(x, r2.shift(-1), dates)
        pd.testing.assert_series_equal(got, want, check_names=False)


def test_garch_member_is_garch_on_closes(gapped: pd.DataFrame) -> None:
    dates = refit_dates(gapped, step=STEP)
    got = garch_member().run(gapped, dates, 0)['v1']
    pd.testing.assert_series_equal(got, garch_forecast(gapped['Close'], dates), check_names=False)


def test_rarv_single_speed_forecast_is_c_times_ewma_of_P(gapped, monkeypatch) -> None:
    # fix the fitted parameters, then the forecast must be c * s_t with s_t including today's P
    kappa, c = 0.1, 1.5
    monkeypatch.setattr(rarv, 'fit_rarv', lambda *a, **k: np.array([logit(kappa), np.log(c)]))
    dates = refit_dates(gapped, step=STEP)
    got = rarv.rarv_forecast(gapped, dates, hmm=None)
    idx = FEATURE_SETS['std'].features(gapped).index
    P = _hand_P(gapped).reindex(idx).to_numpy()
    s, path = P[:20].mean(), []
    for p in P:
        s = s + kappa * (p - s)
        path.append(s)
    want = pd.Series(c * np.array(path), index=idx)
    assert np.allclose(got, want.loc[got.index], rtol=1e-12, atol=0)


class _SignStub(BaseEstimator):
    # stands in for RegimeHMM: state 0 on up days, 1 on down days; records each fit's last date
    last_train: ClassVar[list[pd.Timestamp]] = []

    def __init__(self, n_states: int = 2, seed: int = 0):
        self.n_states = n_states
        self.seed = seed
        self.feature_set = FEATURE_SETS['std']

    def fit(self, prices):
        _SignStub.last_train.append(prices.index[-1])
        return self

    def predict_proba(self, prices):
        f = self.feature_set.features(prices)
        return pd.DataFrame(np.eye(2)[(f['ZRet'] <= 0).astype(int)], index=f.index)


def test_rarv_regime_speeds_follow_state_columns(gapped, monkeypatch) -> None:
    kappas, c = np.array([0.5, 0.02]), 1.3
    monkeypatch.setattr(rarv, 'fit_rarv', lambda *a, **k: np.r_[logit(kappas), np.log(c)])
    _SignStub.last_train = []
    dates = refit_dates(gapped, step=STEP)
    got = rarv.rarv_forecast(gapped, dates, hmm=_SignStub())
    f = FEATURE_SETS['std'].features(gapped)
    P = _hand_P(gapped).reindex(f.index).to_numpy()
    k = np.where(f['ZRet'].to_numpy() > 0, kappas[0], kappas[1])
    s, path = P[:20].mean(), []
    for p, kk in zip(P, k):
        s = s + kk * (p - s)
        path.append(s)
    want = pd.Series(c * np.array(path), index=f.index)
    assert np.allclose(got, want.loc[got.index], rtol=1e-12, atol=0)
    # each block's state model is fitted only on days before its refit date
    assert all(last < d for last, d in zip(_SignStub.last_train, dates))


def test_dm_is_newey_west_bartlett_with_the_logged_lag() -> None:
    rng = np.random.default_rng(0)
    n = 600
    e = rng.normal(size=n)
    d = np.empty(n)
    d[0] = e[0]
    for t in range(1, n):
        d[t] = 0.5 * d[t - 1] + e[t]
    d = d + 0.1
    idx = pd.bdate_range('2000-01-03', periods=n)
    t_pkg, _ = dm_test(pd.Series(d, idx), pd.Series(0.0, idx))
    L = int(4 * (n / 100) ** (2 / 9))
    dc = d - d.mean()
    s = dc @ dc / n + 2 * sum((1 - j / (L + 1)) * (dc[j:] @ dc[:-j]) / n for j in range(1, L + 1))
    assert t_pkg == pytest.approx(d.mean() / np.sqrt(s / n), rel=2e-3)
