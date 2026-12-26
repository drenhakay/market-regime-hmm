from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_hmm.alert import (
    CHALLENGER,
    N_STATES,
    calibrated_p_crisis,
    check_causal,
    frontier,
    run_alert,
)
from regime_hmm.data import DATA_DIR, load_prices
from regime_hmm.simulate import regime_prices

MIN_TRAIN, STEP = 1000, 200


@pytest.fixture(scope='module')
def prices() -> pd.DataFrame:
    return regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1600, 1)[0]


@pytest.fixture(scope='module')
def alert(prices: pd.DataFrame) -> pd.DataFrame:
    return run_alert(prices, min_train=MIN_TRAIN, step=STEP)


def test_run_alert_contract(alert: pd.DataFrame) -> None:
    probs = alert[[f'p{k}' for k in range(N_STATES)]]
    assert np.allclose(probs.sum(axis=1), 1)
    assert alert['p_crisis'].equals(alert[f'p{N_STATES - 1}'])
    # the alert is on exactly when the crisis state is the most likely one
    assert (alert['alert'] == (probs.to_numpy().argmax(axis=1) == N_STATES - 1)).all()
    assert alert['alert'].dtype == bool


def _matches_lock() -> bool:
    # the fitting libraries whose versions decide the fitted numbers
    from importlib.metadata import version

    lock = Path(__file__).parents[1] / 'requirements-lock.txt'
    pins = dict(line.split('==') for line in lock.read_text().split() if '==' in line)
    return all(version(n) == pins[n] for n in ('numpy', 'scipy', 'scikit-learn', 'hmmlearn'))


@pytest.mark.skipif(
    not _matches_lock(), reason='library versions differ from requirements-lock.txt'
)
def test_alert_matches_the_saved_simulated_run(alert: pd.DataFrame) -> None:
    # the saved file was made with the versions in requirements-lock.txt; a failure here means a
    # library update changed the fitted model, so published numbers may not reproduce
    saved = pd.read_csv(
        Path(__file__).parent / 'data' / 'alert_simulated.csv', index_col='date', parse_dates=True
    )
    assert alert.index.equals(saved.index)
    assert (alert['alert'] == saved['alert']).all()
    np.testing.assert_allclose(alert['p_crisis'], saved['p_crisis'], atol=1e-6)


def test_alert_is_causal() -> None:
    check_causal(lambda p: run_alert(p, min_train=MIN_TRAIN, step=STEP))


def test_check_causal_catches_tomorrows_probability() -> None:
    def leaky(p: pd.DataFrame) -> pd.DataFrame:
        out = run_alert(p, min_train=MIN_TRAIN, step=STEP)
        out['p_crisis'] = out['p_crisis'].shift(-1).fillna(0.0)  # tomorrow's P(crisis)
        return out

    with pytest.raises(ValueError, match='uses future data'):
        check_causal(leaky)


def test_calibration_learns_only_from_days_before_start(
    prices: pd.DataFrame, alert: pd.DataFrame
) -> None:
    p = alert['p_crisis']
    start = p.index[len(p) // 2]
    cal = calibrated_p_crisis(p, prices, start=start)
    assert cal.index[0] == start
    # widening every later day's range changes the full-sample benchmark threshold, but must not
    # change the calibration, whose labels come from prices before start only
    later = prices.index >= start
    wild = prices.copy()
    wild.loc[later, 'High'] *= 1.05
    wild.loc[later, 'Low'] /= 1.05
    assert cal.equals(calibrated_p_crisis(p, wild, start=start))
    # an increasing map never reorders days, so the alert ranking is unchanged
    order = np.argsort(p[cal.index].to_numpy(), kind='stable')
    assert np.all(np.diff(cal.to_numpy()[order]) >= 0)
    with pytest.raises(ValueError, match='both before and after'):
        calibrated_p_crisis(p, prices, start=p.index[0])


@pytest.mark.slow
def test_alert_matches_the_published_version() -> None:
    cache = DATA_DIR / 'GSPC_wf_states_1000_21_3.parquet'
    if not cache.exists():
        pytest.skip('needs the cached 13 November walk-forward states in data/')
    old = pd.read_parquet(cache)
    new = run_alert(load_prices('^GSPC'))
    shared = old.index.intersection(new.index)
    cols = [f'p{k}' for k in range(N_STATES)]
    assert len(shared) == len(old)
    assert np.allclose(new.loc[shared, cols], old.loc[shared, cols], atol=1e-8)
    assert (new.loc[shared, 'alert'] == (old.loc[shared, 'state'] == N_STATES - 1)).all()


def test_challenger_features_and_causality(prices: pd.DataFrame) -> None:
    feats = CHALLENGER.features(prices)
    assert list(feats.columns) == ['Return', 'RangeVol', 'Range']
    assert (feats['RangeVol'] > 0).all()
    # the challenger keeps everything else frozen, so only the features differ
    out = run_alert(prices, min_train=MIN_TRAIN, step=STEP, features=CHALLENGER)
    assert list(out.columns) == ['p0', 'p1', 'p2', 'p_crisis', 'alert']
    check_causal(lambda p: run_alert(p, min_train=MIN_TRAIN, step=STEP, features=CHALLENGER))


def _row(detector: str, missed: int, entry: float, fa: float, crisis: float, **kw) -> dict:
    return {
        'detector': detector,
        'missed (max)': missed,
        'median entry lag (mean)': entry,
        'false alarms per year (mean)': fa,
        'false alarms per year (min)': kw.get('fa_min', fa),
        'crisis % (mean)': crisis,
    }


def test_frontier_rule() -> None:
    hmm = _row('HMM alert (frozen)', 0, 1.0, 1.4, 15.0, fa_min=1.3)
    table = pd.DataFrame(
        [
            hmm,
            _row('slower, fewer alarms', 0, 3.0, 0.2, 10.0),  # trades speed: does not beat it
            _row('ties', 0, 1.0, 1.3, 15.0),  # equal everywhere: not strictly better
            _row('beats it', 0, 1.0, 1.0, 12.0),
            _row('beats it but always in crisis', 0, -5.0, 0.5, 40.0),
            _row('misses one', 1, 0.0, 0.1, 5.0),
            _row('misses everything', 3, float('nan'), 0.0, 1.0),
        ]
    )
    beaten_by = frontier(table)
    assert list(beaten_by['detector']) == ['beats it']
    assert frontier(table[~table['detector'].isin(['beats it'])]).empty
