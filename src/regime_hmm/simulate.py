"""
Simulated prices with known regimes, used by the tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ohlc_from_variance(
    daily_var: pd.Series,
    n_steps: int = 78,
    start_price: float = 100.0,
    rng: np.random.Generator | None = None,
    shocks: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Synthetic daily OHLC prices. Each day is simulated as n_steps small normal moves starting
    from the open sized so variance is daily_var.
    """
    # a fresh generator per call; a default made in the signature would be shared across calls
    if rng is None:
        rng = np.random.default_rng()
    if shocks is None:
        shocks = rng.standard_normal((len(daily_var), n_steps))

    if shocks.shape != (len(daily_var), n_steps):
        raise ValueError(
            f'shocks must have shape (n_days, n_steps) = {(len(daily_var), n_steps)}; '
            f'got {shocks.shape}'
        )

    sigma = ((daily_var.to_numpy() / n_steps) ** 0.5)[:, None]
    moves = shocks * sigma
    running_totals = np.cumsum(moves, axis=1)
    paths = np.hstack([np.zeros((len(daily_var), 1)), running_totals])

    day_ret = paths[:, -1]
    log_close = np.log(start_price) + np.cumsum(day_ret)
    log_open = np.concatenate([[np.log(start_price)], log_close[:-1]])

    high = np.exp(log_open + paths.max(axis=1))
    low = np.exp(log_open + paths.min(axis=1))
    close = np.exp(log_open + paths[:, -1])
    open_ = np.exp(log_open)
    return pd.DataFrame(
        {'Open': open_, 'High': high, 'Low': low, 'Close': close}, index=daily_var.index
    )


def regime_prices(
    transmat: np.ndarray, vols: np.ndarray, start: str, n_days: int = 5000, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Synthetic prices. A hidden Markov chain with transmat as transition matrix picks each day's regime.
    Prices come from ohlc_from_variance.
    """
    rng = np.random.default_rng(seed)
    transmat = np.asarray(transmat)
    vols = np.asarray(vols)
    K = len(vols)
    # shape first, so a 1-D transmat fails here rather than inside .sum(axis=1)
    if transmat.shape != (K, K) or not np.allclose(transmat.sum(axis=1), 1):
        raise ValueError(
            f'transmat must be {K} x {K} (one row and column per vol) with each row summing '
            f'to 1; got shape {transmat.shape}'
        )

    dates = pd.bdate_range(start, periods=n_days)
    states = np.zeros(n_days, dtype=int)

    for i in range(1, n_days):
        states[i] = rng.choice(K, p=transmat[states[i - 1]])

    daily_var = pd.Series(vols[states] ** 2, index=dates)
    prices = ohlc_from_variance(daily_var=daily_var, rng=rng)
    return (prices, pd.Series(states, index=dates, name='state'))


def igarch_prices(
    start: str,
    n_days: int = 5000,
    lam: float = 0.94,
    omega: float = 1e-7,
    var0: float = 1e-4,
    n_steps: int = 78,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Synthetic prices with IGARCH(1, 1) volatility and no regimes. Omega > 0 stops variance
    drifting to zero.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    shocks = rng.standard_normal((n_days, n_steps))
    u = shocks.sum(axis=1) / np.sqrt(n_steps)
    var = np.empty(n_days)
    var[0] = var0
    for t in range(1, n_days):
        var[t] = omega + lam * var[t - 1] + (1 - lam) * var[t - 1] * u[t - 1] ** 2
    daily_var = pd.Series(var, index=dates)
    prices = ohlc_from_variance(daily_var=daily_var, n_steps=n_steps, shocks=shocks)
    return prices, daily_var
