import numpy as np
import pandas as pd
import pytest

from regime_hmm.events import (
    entry_exit_lags,
    false_alarms,
    seed_scorecard,
    spells,
    vol_episodes,
)

IDX = pd.bdate_range('2020-01-01', periods=60)


def _flags(*runs: tuple[int, int], index: pd.DatetimeIndex = IDX) -> pd.Series:
    # True on the given (first, last) row positions, inclusive
    out = pd.Series(False, index=index)
    for a, b in runs:
        out.iloc[a : b + 1] = True
    return out


def test_spells_finds_each_run() -> None:
    sp = spells(_flags((2, 4), (6, 6)))
    assert list(sp['length']) == [3, 1]
    assert sp['start'].iloc[0] == IDX[2]
    assert sp['end'].iloc[1] == IDX[6]


def test_entry_and_exit_lags() -> None:
    bench = _flags((20, 29))
    late = entry_exit_lags(_flags((22, 35)), bench).iloc[0]
    assert (late['entry_lag'], late['exit_lag'], late['missed']) == (2, 6, False)
    early = entry_exit_lags(_flags((15, 25)), bench).iloc[0]
    assert early['entry_lag'] == -5
    missed = entry_exit_lags(_flags((40, 45)), bench).iloc[0]
    assert missed['missed']
    assert np.isnan(missed['entry_lag'])


def test_false_alarm_classes() -> None:
    bench = _flags((30, 39))
    fa = false_alarms(_flags((5, 7), (18, 20), (32, 36)), bench).set_index('start')
    # ends 22 rows before the episode: too early to be a warning
    assert fa.loc[IDX[5], 'false_alarm']
    assert fa.loc[IDX[5], 'flip']  # 3 days, a short spell
    # ends 10 rows before the episode starts: an early warning, not a false alarm
    assert fa.loc[IDX[18], 'early_warning']
    assert not fa.loc[IDX[18], 'false_alarm']
    assert fa.loc[IDX[32], 'overlaps']


def test_false_alarms_per_year() -> None:
    idx = pd.date_range('2020-01-01', '2022-01-01', freq='D')
    alerts = _flags((10, 12), (200, 205), (500, 502), index=idx)
    table, _, _ = seed_scorecard({0: alerts}, pd.Series(False, index=idx))
    years = (idx[-1] - idx[0]).days / 365.25
    assert table.loc[0, 'false alarms per year'] == pytest.approx(3 / years)


def test_episode_under_way_at_window_start_is_not_scored_for_entry() -> None:
    bench = _flags((10, 25), (40, 45))
    alerts = _flags((10, 27), (42, 46))
    start = IDX[15]  # the first episode began before the window
    table, lags, _ = seed_scorecard({0: alerts}, bench, start=start)
    # only the second episode counts: entered 2 rows late, nothing missed
    assert list(lags.columns) == [IDX[40]]
    assert table.loc[0, 'median entry'] == 2
    assert table.loc[0, 'missed'] == 0
    # the alert spell over the first episode is still a real call, not a false alarm
    assert table.loc[0, 'false alarms per year'] == 0


def test_vol_episodes_finds_a_known_high_volatility_block() -> None:
    idx = pd.bdate_range('2010-01-01', periods=600)
    width = pd.Series(0.01, index=idx)
    width.iloc[300:340] = 0.05  # a 40-day block of wide daily ranges
    close = pd.Series(100.0, index=idx)
    prices = pd.DataFrame(
        {
            'Open': close,
            'High': close * np.exp(width / 2),
            'Low': close * np.exp(-width / 2),
            'Close': close,
        }
    )
    eps = spells(vol_episodes(prices))
    assert len(eps) == 1
    assert (eps['start'].iloc[0], eps['end'].iloc[0]) == (idx[300], idx[339])


def test_vol_episodes_with_another_daily_measure() -> None:
    idx = pd.bdate_range('2010-01-01', periods=600)
    move = pd.Series(0.005, index=idx)
    # a 60-day block of large close-to-close moves, ranges unchanged; a ramp, so the q 0.9
    # threshold falls between calm and crisis values instead of tying with either
    move.iloc[300:360] = np.linspace(0.02, 0.04, 60)
    close = 100 * np.exp(move.cumsum())
    prices = pd.DataFrame(
        {'Open': close, 'High': close * 1.01, 'Low': close / 1.01, 'Close': close}
    )
    # the block shows only in close-to-close moves, which the daily argument swaps in
    daily = np.log(prices['Close']).diff().abs()
    eps = spells(vol_episodes(prices, daily=daily))
    assert (eps['start'].iloc[0], eps['end'].iloc[0]) == (idx[300], idx[359])
