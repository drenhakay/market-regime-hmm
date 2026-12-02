from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import load_prices, emissions, ewma_var
from src.evaluate import forward_labels, har_forecast
from src.backtest import days_per_year

HORIZONS = (1, 5, 21)
KINDS = ("rel", "abs")


def market_inputs(ticker: str, end: str | None = None, min_train: int = 1000) -> dict:
    """
    Everything needed to score a market, end is the last scoring date.
    """

    prices = load_prices(ticker)
    close = prices["Close"]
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

    assert all(np.isfinite(np.log(s.reindex(dates))).all() for s in inputs), "gap in inputs"

    labels = {
        kind: forward_labels(close, h=5, target_rate=0.10, kind=kind, year=year)[0]
        for kind in KINDS
    }

    return {
        "close": close,
        "year": year,
        "dates": dates,
        "ewma": ewma,
        "ewma88": ewma88,
        "har": har,
        "base": base,
        "labels": labels,
    }
