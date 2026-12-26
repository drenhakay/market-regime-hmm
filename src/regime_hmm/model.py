"""
RegimeHMM, a Gaussian HMM with a scikit-learn style interface, and its expanding-window
walk-forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.utils.validation import check_is_fitted

from regime_hmm.backtest import _filtered_probs
from regime_hmm.data import FEATURE_SETS, FeatureSet
from regime_hmm.hmm import fit_hmm


@dataclass(frozen=True)
class WalkForwardResult:
    """
    Output of walk_forward.
    frame: the out-of-sample forecast with state probabilities and v{h}
    models: fitted models of each refit
    refit_dates: the first day each model forecasts
    """

    frame: pd.DataFrame
    models: list[RegimeHMM]
    refit_dates: pd.DatetimeIndex


class RegimeHMM(BaseEstimator):
    """
    Gaussian HMM with a scikit-learn style interface: filtered state probabilities for any
    history, states ordered from calmest to most volatile. The default features are the crisis
    alert's. predict_variance needs a standardised feature set such as FEATURE_SETS['std'] and
    belongs to the closed volatility-forecasting study.
    """

    def __init__(
        self,
        feature_set: FeatureSet = FEATURE_SETS['current'],
        n_states: int = 3,
        seed: int = 0,
        n_restarts: int = 8,
        stickiness: float = 0.0,
    ) -> None:
        self.feature_set = feature_set
        self.n_states = n_states
        self.seed = seed
        self.n_restarts = n_restarts
        self.stickiness = stickiness

    def fit(self, prices: pd.DataFrame) -> RegimeHMM:
        """
        Fit the HMM on the training prices and store its parameters with states ranked by the
        feature set's rank column (0 = calmest)
        """
        arr = self.feature_set.features(prices).to_numpy()
        self.hmm_ = fit_hmm(
            arr,
            n_states=self.n_states,
            seed=self.seed,
            n_restarts=self.n_restarts,
            stickiness=self.stickiness,
        )
        self.order_ = np.argsort(self.hmm_.means_[:, self.feature_set.rank_idx])
        self.transmat_ = self.hmm_.transmat_[np.ix_(self.order_, self.order_)]
        self.means_ = self.hmm_.means_[self.order_]
        self.covars_ = self.hmm_.covars_[self.order_]
        self.startprob_ = self.hmm_.startprob_[self.order_]
        return self

    def predict_proba(self, prices: pd.DataFrame, horizon: int = 0) -> pd.DataFrame:
        """
        Filtered state probabilities for every day, using data up to that day only p0 is calmest.

        Horizon pushes probabilities forward by that many days.
        """
        if horizon < 0:
            raise ValueError('Horizon cannot be < 0.')

        check_is_fitted(self)
        features = self.feature_set.features(prices)
        raw = _filtered_probs(self.hmm_, X_seq=features.to_numpy(), n_past=0)
        ranked = raw[:, self.order_]
        for _ in range(horizon):
            ranked = ranked @ self.transmat_
        return pd.DataFrame(
            ranked,
            index=features.index,
            columns=[f'p{i}' for i in range(self.n_states)],
        )

    def predict_variance(
        self, prices: pd.DataFrame, horizons: tuple[int, ...] = (1, 5, 21)
    ) -> pd.DataFrame:
        """
        Variance forecasts made at each close. v1 is the model's expected squared log return
        for the next day. v{h} for h > 1 sums the expected ZRet² over the next h days, with
        the scale held at today's value. That makes v{h} for h > 1 a slight underestimate of
        the model's own expectation.
        """
        if self.feature_set.scale is None:
            raise ValueError(
                f'feature set {self.feature_set.name!r} is not standardised; '
                'variance forecasts need standardised returns'
            )
        if any(horizon < 1 for horizon in horizons):
            raise ValueError('Horizon cannot be less than 1')

        probs = self.predict_proba(prices)
        q = probs.to_numpy()
        r = self.feature_set.ret_idx
        zret_sq = self.covars_[:, r, r] + (self.means_[:, r] ** 2)
        multipliers = []
        for _ in range(max(horizons)):
            q = q @ self.transmat_
            multipliers.append(q @ zret_sq)

        scale = self.feature_set.scale(prices).reindex(probs.index)
        scale_arr = scale.to_numpy()
        total = np.cumsum(multipliers, axis=0)
        forecast = {f'v{h}': scale_arr * total[h - 1] for h in horizons}
        return pd.DataFrame(forecast, index=probs.index)

    def walk_forward(
        self,
        prices: pd.DataFrame,
        min_train: int = 1000,
        step: int = 21,
        horizons: tuple[int, ...] = (1, 5, 21),
    ) -> WalkForwardResult:
        """
        Shortcut for walk_forward(...). The model itself is used as a template and is not fitted.
        """
        return walk_forward(self, prices, min_train, step, horizons)


def walk_forward(
    model: RegimeHMM,
    prices: pd.DataFrame,
    min_train: int = 1000,
    step: int = 21,
    horizons: tuple[int, ...] = (1, 5, 21),
) -> WalkForwardResult:
    """
    Replay the model through history. Refit all 'step' days on all earlier data and forecast the
    next step days. Every forecast comes from a model that never saw that day.
    """
    if step < 1:
        raise ValueError(f'step must be at least 1; got {step}')
    dates = model.feature_set.features(prices).index

    frames = []
    fits = []
    refit_dates = []
    n = len(dates)
    if min_train >= n:
        raise ValueError(
            f'min_train={min_train} but only {n} feature rows; nothing left to forecast'
        )

    t = min_train
    while t < n:
        end = min(t + step, n)
        fitted = clone(model).fit(prices.loc[: dates[t - 1]])
        history = prices.loc[: dates[end - 1]]
        probs = fitted.predict_proba(history)
        # a feature set with no scale (e.g. the regime alert's) has probabilities only
        if model.feature_set.scale is None:
            df = probs
        else:
            df = pd.concat([probs, fitted.predict_variance(history, horizons)], axis=1)
        block = df.loc[dates[t] : dates[end - 1]]
        frames.append(block)
        fits.append(fitted)
        refit_dates.append(dates[t])
        t = end
    return WalkForwardResult(
        frame=pd.concat(frames), models=fits, refit_dates=pd.DatetimeIndex(refit_dates)
    )
