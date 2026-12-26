"""
Regime-adaptive range volatility (RARV) forecaster, from the volatility-forecasting study that was
closed as a negative result. Kept so that study's results reproduce; the crisis alert does not use it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import clone

from regime_hmm.data import FEATURE_SETS
from regime_hmm.model import RegimeHMM
from regime_hmm.scales import _overnight_daily


def rarv_path(P: np.ndarray, kappa: np.ndarray, s0: float) -> np.ndarray:
    s = s0
    states = []
    for p, k in zip(P.tolist(), kappa.tolist()):
        s = s + k * (p - s)
        states.append(s)
    return np.array(states)


def fit_rarv(
    P: np.ndarray, y: np.ndarray, pi: np.ndarray, s0: float, theta0: np.ndarray, burn: int = 20
) -> np.ndarray:
    K = pi.shape[1]

    def loss(theta: np.ndarray) -> float:
        kappas = expit(theta[:K])
        c = np.exp(theta[K])
        s = rarv_path(P, pi @ kappas, s0)[burn:]
        v = c * s
        return float(np.mean(np.log(v) + y[burn:] / v))

    return minimize(loss, theta0, method='L-BFGS-B').x


def rarv_forecast(
    prices: pd.DataFrame,
    refit_dates: pd.DatetimeIndex,
    hmm: RegimeHMM | None = None,
    seed: int = 0,
    burn: int = 20,
) -> pd.Series:
    idx = (
        FEATURE_SETS['std'].features(prices).index
        if hmm is None
        else hmm.feature_set.features(prices).index
    )
    P = _overnight_daily(prices).reindex(idx).to_numpy()
    y = (np.log(prices['Close']).diff() ** 2).shift(-1).reindex(idx).to_numpy()
    s0 = float(np.mean(P[:burn]))
    K = 1 if hmm is None else hmm.n_states
    theta = np.r_[np.full(K, logit(0.06)), 0.0]
    blocks = []
    for k, (start, stop) in enumerate(zip(refit_dates, [*refit_dates[1:], None])):
        pos = idx.searchsorted(start)
        end = len(idx) if stop is None else idx.searchsorted(stop)
        if hmm is None:
            pi = np.ones((len(idx), 1))
        else:
            est = clone(hmm).set_params(seed=seed)
            est.fit(prices[prices.index < start])
            pi = est.predict_proba(prices).to_numpy()

        if k == 0:
            theta[K] = np.log(np.nanmean(y[burn : pos - 1]) / np.mean(P[burn : pos - 1]))

        theta = fit_rarv(
            P[: pos - 1], y[: pos - 1], pi=pi[: pos - 1], s0=s0, theta0=theta, burn=burn
        )
        kappas = expit(theta[:K])
        c = np.exp(theta[K])
        v = c * rarv_path(P[:end], pi[:end] @ kappas, s0)[pos:end]
        blocks.append(pd.Series(v, index=idx[pos:end]))

    return pd.concat(blocks)
