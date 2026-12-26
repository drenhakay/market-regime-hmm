"""
Statistical jump model fitted walk-forward, one of the crisis alert's rivals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from jumpmodels.jump import JumpModel

from regime_hmm.data import FEATURE_COLS


def walk_forward_jump(
    X: np.ndarray,
    dates: pd.DatetimeIndex,
    min_train: int = 1000,
    step: int = 21,
    jump_penalty: float = 0.0,
) -> pd.DataFrame:
    """
    Expanding-window walk-forward state inference.

    Each model is fit on a standardised X[:t] and labels the next `step` days with predict_online.
    Only two states, crisis and calm. The model is refit for each step increase, and a
    dataframe of each day's crisis alert (True/False) is returned.
    """
    pieces = []
    t = min_train
    vol_col = FEATURE_COLS.index('Vol20')
    while t < len(X):
        end = min(t + step, len(X))

        mean_train = X[:t].mean(axis=0)
        std_train = X[:t].std(axis=0)

        Z = (X[:end] - mean_train) / std_train

        model = JumpModel(
            n_components=2,
            jump_penalty=jump_penalty,
            cont=False,
            n_init=10,
            random_state=0,
        ).fit(Z[:t])

        crisis = model.centers_[:, vol_col].argmax()
        predictions = model.predict_online(Z[:end])[t:end]
        predictions = predictions == crisis
        frame = pd.DataFrame({'alert': predictions}, index=dates[t:end])
        pieces.append(frame)
        t = end
    return pd.concat(pieces)
