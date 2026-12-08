from __future__ import annotations

import numpy as np
import pandas as pd

from regime_hmm.backtest import days_per_year
from regime_hmm.data import emissions, ewma_var, load_prices
from regime_hmm.evaluate import forward_labels, har_forecast

HORIZONS = (1, 5, 21)
KINDS = ('rel', 'abs')


def market_inputs(ticker: str, end: str | None = None, min_train: int = 1000) -> dict:
    """
    Everything needed to score a market, end is the last scoring date.
    """

    prices = load_prices(ticker)
    close = prices['Close']
    year = days_per_year(close.index)

    ewma = ewma_var(close)
    ewma88 = ewma_var(close, lam=0.88)
    har = {h: har_forecast(close, h=h) for h in HORIZONS}
    r2 = np.log(close).diff() ** 2
    base = {h: r2.rolling(h).sum().rolling(year).median() for h in HORIZONS}

    _, dates, _ = emissions(prices)
    dates = dates[min_train:]
    inputs = [ewma, ewma88, *har.values(), *base.values()]
    start = max([dates[0]] + [s.dropna().index[0] for s in inputs])

    if end is None:
        last = dates[-1]
    else:
        last = pd.Timestamp(end)

    dates = dates[(dates >= start) & (dates <= last)]

    assert all(np.isfinite(np.log(s.reindex(dates))).all() for s in inputs), 'gap in inputs'

    labels = {
        kind: forward_labels(close, h=5, target_rate=0.10, kind=kind, year=year)[0]
        for kind in KINDS
    }

    return {
        'close': close,
        'year': year,
        'dates': dates,
        'ewma': ewma,
        'ewma88': ewma88,
        'har': har,
        'base': base,
        'labels': labels,
    }


def forecasts(
    frame: pd.DataFrame, params: dict, ewma: pd.Series, ret_col: int, h: int = 5
) -> pd.DataFrame:
    """
    Variance forecasts at each close: v1 for next day, v{h} for the next h days.

    Only valid for feature sets whose ret_col is a return over the previous day's EWMA volatility
    """
    block = params['refit_date'].searchsorted(frame.index, side='right') - 1
    transition_matrix = params['transmat'][block]
    second_moment = (
        params['covars'][block][:, :, ret_col, ret_col] + params['means'][block][:, :, ret_col] ** 2
    )
    K = params['transmat'].shape[1]
    q = frame[[f'p{k}' for k in range(K)]].to_numpy()

    multipliers = []
    for _ in range(h):
        q = np.einsum('nk,nkl->nl', q, transition_matrix)
        multipliers.append((q * second_moment).sum(axis=1))

    ewma_now = ewma.reindex(frame.index).to_numpy()

    return pd.DataFrame(
        {
            'v1': ewma_now * multipliers[0],
            f'v{h}': ewma_now * np.sum(multipliers, axis=0),
        },
        index=frame.index,
    )
