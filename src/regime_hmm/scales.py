"""
Volatility scales: EWMA of squared returns and of the Parkinson range. The crisis alert's
challenger and its range-based rivals use them, as did the closed forecasting study.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

Scale = Callable[[pd.DataFrame], pd.Series]


def _smooth(daily: pd.Series, lam: float) -> pd.Series:
    return daily.ewm(alpha=1 - lam, adjust=False).mean()


def _parkinson_daily(prices: pd.DataFrame) -> pd.Series:
    parkinson = (np.log(prices['High'] / prices['Low']) ** 2) / (4 * np.log(2))
    return parkinson


def _overnight_daily(prices: pd.DataFrame) -> pd.Series:
    gap = np.log(prices['Open'] / prices['Close'].shift(1))
    return gap**2 + _parkinson_daily(prices)


def ewma(lam: float = 0.94) -> Scale:
    """
    EWMA of squared close-to-close log returns (RiskMetrics). The default scale.
    Returns a function from prices to daily variance known at each close.
    """

    def scale(prices: pd.DataFrame) -> pd.Series:
        r2 = np.log(prices['Close']).diff() ** 2
        return _smooth(r2, lam=lam)

    scale.__name__ = f'ewma_{lam}'
    return scale


def parkinson(lam: float = 0.94) -> Scale:
    """
    EWMA of the Parkinson range variance ln(High / Low)^2 / (4 ln 2). Uses the whole
    day's path, so it is less noisy than squared returns, but misses overnight gaps.
    """

    def scale(prices: pd.DataFrame) -> pd.Series:
        return _smooth(_parkinson_daily(prices), lam)

    scale.__name__ = f'parkinson_{lam}'
    return scale


def parkinson_overnight(lam: float = 0.94) -> Scale:
    """
    EWMA of the overnight gap ln(Open / previous Close)^2 plus the Parkinson range variance,
    so moves between sessions count too. Reduces to parkinson where the data source sets
    the open to the previous close.
    """

    def scale(prices: pd.DataFrame) -> pd.Series:
        return _smooth(_overnight_daily(prices), lam=lam)

    scale.__name__ = f'parkinson_overnight_{lam}'
    return scale
