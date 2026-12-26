"""
Forecast evaluation (QLIKE, Diebold-Mariano, HAR) from the closed volatility-forecasting study.
garch_forecast also gives the crisis alert's GJR-GARCH rival its forecasts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from sklearn.linear_model import LinearRegression, LogisticRegression

from regime_hmm.backtest import days_per_year


def forward_labels(
    close: pd.Series,
    h: int = 5,
    target_rate: float = 0.1,
    kind: str = 'rel',
    year: int | None = None,
) -> tuple[pd.Series, float]:
    """
    Volatile-week labels from closes alone: True if the next h days' realised variance is in the
    top target_rate of days, False otherwise. Also returns the cutoff.

    kind='abs' ranks the forward variance itself; kind='rel' ranks it over the trailing one-year
    median of h-day variance known at t, so calm years still get volatile weeks. Days with no
    forward window (the last h) or no baseline (the first year, 'rel' only) are dropped, not False.
    year is the baseline length in rows; by default days_per_year of close.
    """
    if year is None:
        year = days_per_year(close.index)
    r = np.log(close).diff()
    var = (r**2).rolling(h).sum()
    fwd = var.shift(-h)
    q = 1 - target_rate

    if kind == 'abs':
        score = fwd

    elif kind == 'rel':
        med_var = var.rolling(year).median()
        score = fwd / med_var

    else:
        raise ValueError(f'Kind must be `abs` or `rel`, got {kind!r}')

    # a zero baseline gives inf, which dropna would keep
    score = score.replace([np.inf, -np.inf], np.nan).dropna()
    target = score.quantile(q)
    label = score >= target
    return label, target


def walk_forward_logit(
    x: pd.DataFrame,
    label: pd.Series,
    h: int = 5,
    step: int = 21,
    min_pos: int = 20,
    year: int | None = None,
) -> pd.Series:
    """
    Walk-forward logistic calibration of raw scores, refits every step rows and predicts the next.

    An x with no columns gives climatology: the training base rate on the same refit grid. year is
    the warm-up in rows; by default days_per_year of label.
    """
    warmup = year if year is not None else days_per_year(label.index)
    df = pd.concat([x, label.rename('label')], join='inner', axis=1).dropna()
    start = label.index.get_loc(df.index[0])
    expected = label.index[start : start + len(df)]
    assert df.index.equals(expected), 'gap in rows after dropna, the h-row cut would shift'

    assert np.isfinite(df.to_numpy(dtype=float)).all(), 'non-finite value in inputs'

    probs = []

    for T in range((warmup + h), len(df), step):
        train = df.iloc[: T - h]
        if train['label'].sum() < min_pos:
            continue
        test = df.iloc[T : T + step]
        if x.shape[1] == 0:
            probs.append(pd.Series(train['label'].mean(), index=test.index))
            continue
        model = LogisticRegression(C=np.inf, random_state=0)
        model.fit(train[x.columns], train['label'])
        p = model.predict_proba(test[x.columns])
        p = pd.Series(p[:, 1], index=test.index)
        probs.append(p)

    return pd.concat(probs, axis=0)


def har_forecast(close: pd.Series, h: int = 5, step: int = 21, min_train: int = 1000) -> pd.Series:
    """
    HAR-RV forecast (Corsi 2009) of summed variance over the next h days, from daily, weekly and
    monthly means of squared log returns.

    Forecasts are floored at 1e-12 so their logs stay finite.
    """
    r = np.log(close).diff()
    r2_d = r**2
    r2_w = r2_d.rolling(5).mean()
    r2_mon = r2_d.rolling(22).mean()
    target = r2_d.rolling(h).sum().shift(-h)
    df = pd.DataFrame({'r2_d': r2_d, 'r2_w': r2_w, 'r2_mon': r2_mon, 'target': target})
    features = ['r2_d', 'r2_w', 'r2_mon']
    df = df.dropna(subset=features)

    fcsts = []

    for T in range(min_train + h, len(df), step):
        train = df.iloc[: T - h]
        test = df.iloc[T : T + step]
        model = LinearRegression()
        model.fit(train[features], train['target'])
        p = pd.Series(model.predict(test[features]), index=test.index)
        fcsts.append(p)

    return np.maximum(pd.concat(fcsts, axis=0), 1e-12)


def brier_skill(p: pd.Series, p_ref: pd.Series, label: pd.Series) -> float:
    """
    Brier skill of p over p_ref, above 0 means p beats the reference.
    """
    df = (
        pd.concat([p, p_ref, label], join='inner', axis=1, keys=['p', 'p_ref', 'y'])
        .dropna()
        .astype(float)
    )
    m_brier = ((df['p'] - df['y']) ** 2).mean()
    ref_brier = ((df['p_ref'] - df['y']) ** 2).mean()
    return 1 - (m_brier / ref_brier)


def bootstrap_skill(
    p: pd.Series,
    p_ref: pd.Series,
    label: pd.Series,
    block: int = 63,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """
    90% stationary block bootstrap interval for the Brier skill of p over p_ref. Blocks
    of consecutive days with geometric lengths averaging block keep volatility clusters
    and overlapping labels together; both forecasters are scored on the same resample.
    """
    df = (
        pd.concat([p, p_ref, label], join='inner', axis=1, keys=['p', 'p_ref', 'y'])
        .dropna()
        .astype(float)
    )
    e = ((df['p'] - df['y']) ** 2).to_numpy()
    e_ref = ((df['p_ref'] - df['y']) ** 2).to_numpy()
    rng = np.random.default_rng(seed)

    skills = []
    n = len(e)
    pos = np.arange(n)
    # 250 resamples at a time keeps the index arrays small
    for k in range(0, n_boot, 250):
        size = min(250, n_boot - k)
        starts = rng.integers(0, n, (size, n))
        # each position starts a new block with probability 1 / block, so lengths are geometric
        new = rng.random((size, n)) < 1 / block
        new[:, 0] = True
        # where the current block began, carried along each row
        last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
        idx = (np.take_along_axis(starts, last, axis=1) + pos - last) % n
        skills.append(1 - e[idx].mean(axis=1) / e_ref[idx].mean(axis=1))

    lo, hi = np.quantile(np.concatenate(skills), [0.05, 0.95])
    return float(lo), float(hi)


def qlike(f: pd.Series, close: pd.Series) -> pd.Series:
    """
    QLIKE loss per day of a variance forecast f made at t for t+1, against squared log return
    on t+1: log(f) + r^2 / f.

    Lower is better. Days with no forecast or no next-day return are dropped; a forecast that is
    zero, negative or infinite raises, because it would silently drop or dominate the mean.
    """
    given = f.dropna()
    bad = given[~np.isfinite(given) | (given <= 0)]
    if len(bad):
        raise ValueError(
            f'qlike needs positive finite forecasts; {len(bad)} are not, first on '
            f'{bad.index[0].date()}'
        )
    r = np.log(close).diff()
    r2 = (r**2).shift(-1)
    loss = (np.log(f) + r2 / f).dropna()
    return loss


def dm_test(loss: pd.Series, loss_ref: pd.Series) -> tuple[float, float]:
    """
    Diebold-Mariano test on the daily loss difference loss - loss_ref, using a constant-only
    OLS with Newey-West standard errors (lag 4 * (n/100)^(2/9)).

    Negative stat means loss is lower.
    """
    d = (loss - loss_ref).dropna()
    n = len(d)
    L = int(4 * (n / 100) ** (2 / 9))
    X = np.ones(n)
    model = sm.OLS(d, X)
    result = model.fit(cov_type='HAC', cov_kwds={'maxlags': L})
    return float(result.tvalues.iloc[0]), float(result.pvalues.iloc[0])


def range_scores(alert: pd.Series, label: pd.Series) -> tuple[float, float]:
    """
    Range-based recall and precision (Tatbul et al. 2018) of a True/False alert against runs of
    positive labels, on the dates both share.

    Recall per true run is half for any overlap plus half for the front-weighted share of its days
    alerted (day i of l weighted l - i + 1), so catching the onset counts most. Precision per alert
    run is the share of its days inside a true run. Both are means over runs; NaN if there are none.
    """
    df = pd.concat([alert, label], join='inner', axis=1, keys=['a', 'y']).dropna().astype(bool)
    a = df['a'].to_numpy()
    y = df['y'].to_numpy()

    def runs(flags):
        # +1 where a run starts, -1 one past where it ends
        edges = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
        return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))

    recall = []
    for s, e in runs(y):
        w = np.arange(e - s, 0, -1)
        recall.append(0.5 * a[s:e].any() + 0.5 * (w * a[s:e]).sum() / w.sum())
    precision = [y[s:e].mean() for s, e in runs(a)]
    return (
        float(np.mean(recall)) if recall else np.nan,
        float(np.mean(precision)) if precision else np.nan,
    )


def garch_forecast(close: pd.Series, refit_dates: pd.DatetimeIndex, o: int = 0) -> pd.Series:
    # o=1 adds the GJR term: a bigger variance response to falls than to rises
    r = 100 * np.log(close).diff().dropna()
    blocks = []
    for start, stop in zip(refit_dates, [*refit_dates[1:], None]):
        fitted = arch_model(r[r.index < start], mean='Zero', vol='GARCH', p=1, o=o, q=1).fit(
            disp='off'
        )
        hist = r if stop is None else r[r.index < stop]
        block = (
            arch_model(hist, mean='Zero', vol='GARCH', p=1, o=o, q=1)
            .forecast(fitted.params, horizon=1, start=start, reindex=False)
            .variance['h.1']
        )
        blocks.append(block)
    return pd.concat(blocks) / 1e4


def har_on_dates(
    daily: pd.Series, target: pd.Series, refit_dates: pd.DatetimeIndex, min_train: int = 0
) -> pd.Series:
    mu_5 = daily.rolling(5).mean()
    mu_22 = daily.rolling(22).mean()
    cols = ['daily', '5_day_mean', '22_day_mean']
    df = pd.DataFrame({cols[0]: daily, cols[1]: mu_5, cols[2]: mu_22})
    df = df.join(target.rename('y'))
    blocks = []
    for start, stop in zip(refit_dates, [*refit_dates[1:], None]):
        pos = df.index.searchsorted(start)
        train = df.iloc[: pos - 1].dropna()
        if len(train) < min_train:
            continue

        test = df[df.index >= start]
        if stop is not None:
            test = test[test.index < stop]

        test = test.dropna(subset=cols)
        model = LinearRegression().fit(train[cols], train['y'])
        forecast = pd.Series(model.predict(test[cols]), index=test.index)
        blocks.append(forecast)
    out = pd.concat(blocks)
    # OLS can predict a negative variance; flooring it would hand QLIKE a huge loss on that day
    # and swamp the mean, so stop instead and let the caller choose a fix
    bad = out[out <= 0]
    if len(bad):
        raise ValueError(
            f'HAR predicted a non-positive variance on {len(bad)} days, first on '
            f'{bad.index[0].date()}'
        )
    return out
