import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from regime_hmm.evaluate import (
    bootstrap_skill,
    brier_skill,
    dm_test,
    forward_labels,
    garch_forecast,
    har_forecast,
    har_on_dates,
    qlike,
    range_scores,
    walk_forward_logit,
)
from regime_hmm.simulate import igarch_prices, regime_prices

START_DATE = '2000-01-03'


@pytest.fixture(scope='module')
def igarch() -> tuple[pd.Series, pd.Series]:
    # closes plus the true daily variance: var[t] is the variance of the return into day t
    prices, var = igarch_prices(START_DATE, n_days=3000, seed=0)
    return prices['Close'], var


def test_qlike_known_value() -> None:
    close = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range(START_DATE, periods=3))
    f = pd.Series([0.01, 0.02, 0.03], index=close.index)
    loss = qlike(f, close)
    r1, r2 = np.log(1.1), np.log(0.9)
    # the forecast dated t is scored on the return into t+1; the last day has none and is dropped
    assert loss.index.equals(close.index[:2])
    assert np.isclose(loss.iloc[0], np.log(0.01) + r1**2 / 0.01)
    assert np.isclose(loss.iloc[1], np.log(0.02) + r2**2 / 0.02)


def test_qlike_alignment_with_true_variance() -> None:
    # states drawn independently each day, so a shifted variance carries no information about
    # the return it is scored on (unlike IGARCH, where var[t+2] is built from the t+1 return)
    prices, states = regime_prices([[0.5, 0.5], [0.5, 0.5]], [0.005, 0.03], START_DATE, 3000)
    var = pd.Series(np.array([0.005, 0.03])[states] ** 2, index=states.index)
    # the forecast dated t is for the return into t+1
    truth = var.shift(-1)
    mean_loss = {lag: qlike(truth.shift(lag), prices['Close']).mean() for lag in (-1, 0, 1)}
    # a one-day misalignment either way must score worse than the true variance
    assert mean_loss[0] < mean_loss[-1]
    assert mean_loss[0] < mean_loss[1]


def test_dm_sign_and_power() -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range(START_DATE, periods=2000)
    loss_ref = pd.Series(rng.normal(1, 1, 2000), index=idx)
    better = loss_ref - 0.2 + pd.Series(rng.normal(0, 0.5, 2000), index=idx)
    t, p = dm_test(better, loss_ref)
    # negative stat means the first loss is lower
    assert t < 0 and p < 0.01


def test_dm_null() -> None:
    rng = np.random.default_rng(1)
    idx = pd.bdate_range(START_DATE, periods=2000)
    loss_ref = pd.Series(rng.normal(1, 1, 2000), index=idx)
    same = loss_ref + pd.Series(rng.normal(0, 0.5, 2000), index=idx)
    t, _ = dm_test(same, loss_ref)
    assert abs(t) < 3


def test_har_prefix_invariance(igarch: tuple[pd.Series, pd.Series]) -> None:
    close, _ = igarch
    full = har_forecast(close, h=5)
    part = har_forecast(close.iloc[:2000], h=5)
    # forecasts made before the end of the shorter history must not depend on later prices
    assert np.allclose(part, full.loc[part.index])
    assert (full >= 1e-12).all()


def test_har_ignores_later_returns(igarch: tuple[pd.Series, pd.Series]) -> None:
    close, _ = igarch
    # refits start 22 + 1000 + 5 rows in, every 21 rows; change the return 2 days after one
    k = 22 + 1000 + 5 + 21 * 10 + 2
    changed = close.copy()
    changed.iloc[k:] *= 1.5
    a, b = har_forecast(close, h=5), har_forecast(changed, h=5)
    before = a.index < close.index[k]
    # training targets reach h days ahead, so a fit that used rows up to T would see return k
    assert np.allclose(a[before], b[before])
    assert not np.allclose(a[~before], b[~before])


def test_har_starts_after_min_train(igarch: tuple[pd.Series, pd.Series]) -> None:
    close, _ = igarch
    fc = har_forecast(close, h=5, min_train=1000)
    # 22 rows to fill the monthly mean (first return is NaN), then min_train + h training rows
    assert fc.index[0] == close.index[22 + 1000 + 5]


def _jump_close(n: int = 100, k: int = 50) -> pd.Series:
    # small alternating returns with one big return into day k
    r = np.where(np.arange(n) % 2 == 0, 0.001, -0.001)
    r[k] = 0.1
    r[0] = 0.0
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range(START_DATE, periods=n))


def test_forward_labels_window() -> None:
    close = _jump_close()
    label, _ = forward_labels(close, h=5, target_rate=0.05, kind='abs', year=20)
    idx = close.index
    # the label at t covers returns t+1..t+h, so only the 5 days before the jump are volatile
    assert list(label[label].index) == list(idx[45:50])
    assert not label[idx[50]]
    # the last h days have no forward window and are dropped, not False
    assert label.index[-1] == idx[-6]


def test_forward_labels_rel_drops_first_year() -> None:
    close = _jump_close()
    label, _ = forward_labels(close, h=5, target_rate=0.05, kind='rel', year=20)
    # the baseline needs h rows of variance, then a year of them
    assert label.index[0] == close.index[5 + 20 - 1]


def test_forward_labels_rate(igarch: tuple[pd.Series, pd.Series]) -> None:
    close, _ = igarch
    label, _ = forward_labels(close, h=5, target_rate=0.1, kind='rel')
    assert abs(label.mean() - 0.1) < 0.01


def test_forward_labels_bad_kind() -> None:
    with pytest.raises(ValueError):
        forward_labels(_jump_close(), kind='both')


def test_logit_climatology_is_training_base_rate(igarch: tuple[pd.Series, pd.Series]) -> None:
    close, _ = igarch
    label, _ = forward_labels(close, h=5, target_rate=0.1, kind='abs')
    probs = walk_forward_logit(pd.DataFrame(index=label.index), label, h=5, step=21, year=250)
    first = probs.index[0]
    T = label.index.get_loc(first)
    # with no features the forecast is the share of positives in rows before T - h
    assert np.isclose(probs.iloc[0], label.iloc[: T - 5].mean())


def test_logit_ignores_labels_it_could_not_know(igarch: tuple[pd.Series, pd.Series]) -> None:
    close, var = igarch
    label, _ = forward_labels(close, h=5, target_rate=0.1, kind='abs')
    x = np.log(var).reindex(label.index).to_frame('x')
    j = 1500
    flipped = label.copy()
    flipped.iloc[j:] = ~flipped.iloc[j:]
    a = walk_forward_logit(x, label, h=5, step=21, year=250)
    b = walk_forward_logit(x, flipped, h=5, step=21, year=250)
    # a block starting at T trains on labels before T - h, so blocks starting at or before
    # j + h never see a flipped label
    safe = a.index <= label.index[j + 5]
    assert np.allclose(a[safe], b[safe])
    assert not np.allclose(a[~safe], b[~safe])


def test_brier_skill_known_value() -> None:
    idx = pd.bdate_range(START_DATE, periods=4)
    y = pd.Series([True, False, True, False], index=idx)
    p = pd.Series([0.8, 0.2, 0.6, 0.4], index=idx)
    ref = pd.Series(0.5, index=idx)
    # Brier 0.1 against 0.25
    assert np.isclose(brier_skill(p, ref, y), 0.6)
    assert np.isclose(brier_skill(ref, ref, y), 0.0)


def test_bootstrap_skill_interval() -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range(START_DATE, periods=1000)
    y = pd.Series(rng.random(1000) < 0.2, index=idx)
    p = pd.Series(np.where(y, 0.4, 0.15) + rng.normal(0, 0.05, 1000), index=idx).clip(0, 1)
    ref = pd.Series(0.2, index=idx)
    lo, hi = bootstrap_skill(p, ref, y, n_boot=500)
    assert lo < brier_skill(p, ref, y) < hi
    # same seed, same interval
    assert (lo, hi) == bootstrap_skill(p, ref, y, n_boot=500)


def test_range_scores_known_values() -> None:
    idx = pd.bdate_range(START_DATE, periods=10)
    y = pd.Series([False, False, True, True, True, True, False, False, False, False], index=idx)
    exact = y.copy()
    onset = pd.Series(False, index=idx)
    onset.iloc[2] = True
    outside = pd.Series(False, index=idx)
    outside.iloc[8] = True
    assert range_scores(exact, y) == (1.0, 1.0)
    # onset only: half for overlap plus half of the front weight 4 / (4 + 3 + 2 + 1)
    assert np.isclose(range_scores(onset, y)[0], 0.5 + 0.5 * 0.4)
    assert range_scores(outside, y) == (0.0, 0.0)
    assert np.isnan(range_scores(pd.Series(False, index=idx), y)[1])


def test_garch_forecast_follows_the_recursion() -> None:
    # each block's forecasts must come from parameters fitted before the block, run through
    # sigma2[t+1] = omega + alpha * r[t]^2 + beta * sigma2[t] on returns in percent
    close = regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1400, 0)[0][
        'Close'
    ]
    dates = close.index[[1000, 1200]]
    v1 = garch_forecast(close, dates)
    r = 100 * np.log(close).diff().dropna()
    for start, stop in [(dates[0], dates[1]), (dates[1], None)]:
        params = arch_model(r[r.index < start], mean='Zero').fit(disp='off').params
        block = v1[(v1.index >= start) & ((v1.index < stop) if stop is not None else True)] * 1e4
        r_block = r.reindex(block.index)
        # each forecast after the first follows from the previous forecast and that day's return
        implied = (
            params['omega'] + params['alpha[1]'] * r_block**2 + params['beta[1]'] * block.shift(1)
        )
        assert np.allclose(block.iloc[1:], implied.iloc[1:], rtol=1e-8)
    assert v1.index[0] == dates[0]
    assert v1.index.is_unique


def test_har_on_dates_is_ols_on_rows_known_before_the_refit() -> None:
    # one block refitted by hand: OLS on daily, 5 day and 22 day means, trained only on rows whose
    # target was known at the close before the refit date
    close = regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1300, 0)[0][
        'Close'
    ]
    r2 = np.log(close).diff() ** 2
    dates = close.index[[1100]]
    fc = har_on_dates(r2, r2.shift(-1), dates)
    X = pd.DataFrame({'d': r2, 'w': r2.rolling(5).mean(), 'm': r2.rolling(22).mean()})
    data = X.join(r2.shift(-1).rename('y')).iloc[:1099].dropna()
    beta, *_ = np.linalg.lstsq(
        np.column_stack([np.ones(len(data)), data[['d', 'w', 'm']]]), data['y'], rcond=None
    )
    expected = np.maximum(beta[0] + X.loc[fc.index].to_numpy() @ beta[1:], 1e-12)
    assert fc.index[0] == dates[0]
    assert fc.index[-1] == close.index[-1]  # the last day has no target yet but is still forecast
    assert np.allclose(fc, expected, rtol=1e-8)


def test_qlike_rejects_non_positive_forecasts() -> None:
    close = pd.Series(100.0, index=pd.bdate_range('2020-01-01', periods=5))
    f = pd.Series([1e-4, 1e-4, 0.0, 1e-4, np.nan], index=close.index)
    with pytest.raises(ValueError, match='positive finite'):
        qlike(f, close)


def test_har_on_dates_raises_on_negative_prediction() -> None:
    # a target that falls as the input rises makes OLS predict below zero on a large input
    idx = pd.bdate_range('2000-01-03', periods=1300)
    rng = np.random.default_rng(0)
    daily = pd.Series(rng.uniform(1e-5, 2e-4, len(idx)), index=idx)
    daily.iloc[-50:] = 5e-3
    target = 3e-4 - daily
    with pytest.raises(ValueError, match='non-positive variance'):
        har_on_dates(daily, target, idx[[1100]])
