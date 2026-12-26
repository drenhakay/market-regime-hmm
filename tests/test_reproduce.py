import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_hmm.events import seed_scorecard, vol_episodes
from regime_hmm.simulate import regime_prices

# the reproduction script is not part of the package, so load it from its file
_spec = importlib.util.spec_from_file_location(
    'reproduce', Path(__file__).parents[1] / 'alert' / 'reproduce.py'
)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def _row(detector: str, episodes: int, missed: int, entry: float, fa: float, crisis: float) -> dict:
    return {
        'detector': detector,
        'setting': '',
        'episodes': episodes,
        'missed (max)': missed,
        'median entry lag (mean)': entry,
        'false alarms per year (mean)': fa,
        'false alarms per year (min)': fa,
        'crisis % (mean)': crisis,
    }


def test_verdict_rules() -> None:
    rival = _row('rival', 6, 0, 3.0, 0.5, 10.0)  # slower: never beats the alert below
    hmm = 'HMM alert (frozen)'
    ok = pd.DataFrame([_row(hmm, 6, 0, 1.0, 1.0, 12.0), rival])
    few = pd.DataFrame([_row(hmm, 4, 0, 1.0, 1.0, 12.0), rival])
    blind = pd.DataFrame([_row(hmm, 6, 6, np.nan, 0.0, 0.0), rival])
    assert R._verdict(ok, hmm)[0] == 'pass'
    assert R._verdict(few, hmm)[0] == 'no verdict'
    # missing every crisis would otherwise pass, since a missing entry lag never compares
    assert R._verdict(blind, hmm)[0] == 'fail'


def test_matched_comparison_interpolates_inside_the_grid_only() -> None:
    def table(alert_fa: float) -> pd.DataFrame:
        rows = [_row('HMM alert (frozen)', 6, 0, 1.0, alert_fa, 12.0)]
        rows += [
            _row(f, 6, m, e, fa, 10.0)
            for f in R.FAMILIES
            for m, e, fa in ((2, 5.0, 0.5), (1, 3.0, 1.0), (0, 1.0, 2.0))
        ]
        return pd.DataFrame(rows).assign(market='m', window='all')

    inside = R.matched(table(1.5)).iloc[0]
    # halfway between the grid points at 1 and 2 false alarms a year: lag 2, misses 0.5
    assert inside['family entry lag'] == pytest.approx(2.0)
    assert inside['alert lead (days)'] == pytest.approx(1.0)
    assert inside['family missed'] == pytest.approx(0.5)
    assert R.matched(table(3.0))['alert lead (days)'].isna().all()


def test_score_market_aggregates_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    prices = regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1600, 1)[0]
    bench = vol_episodes(prices)
    days = prices.index[300:]
    # two made-up seeds: the benchmark itself, and the benchmark a day late
    runs = {0: bench.loc[days], 1: bench.shift(1, fill_value=False).loc[days]}
    monkeypatch.setattr(R, '_prices', lambda ticker: prices)
    monkeypatch.setattr(R, '_detectors', lambda *a: {('HMM alert (frozen)', ''): runs})
    row = R.score_market('X', challenger=False).iloc[0]
    table, lags, _ = seed_scorecard(runs, bench, start=days[0])
    seeds = table.drop(index=['range', 'mean'])
    assert row['episodes'] == lags.shape[1] > 0
    assert row['missed (max)'] == seeds['missed'].max()
    assert row['median entry lag (mean)'] == pytest.approx(seeds['median entry'].mean())
    assert row['false alarms per year (min)'] == seeds['false alarms per year'].min()
    # spread of lags over crises within each seed, then averaged over seeds
    assert row['entry lag std (mean)'] == pytest.approx(lags.std(axis=1).mean())


def test_score_market_rejects_detectors_on_different_days(monkeypatch: pytest.MonkeyPatch) -> None:
    prices = regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 1600, 1)[0]
    bench = vol_episodes(prices)
    dets = {
        ('HMM alert (frozen)', ''): {0: bench.iloc[300:]},
        ('rival', ''): {0: bench.iloc[300:-1]},  # one day short
    }
    monkeypatch.setattr(R, '_prices', lambda ticker: prices)
    monkeypatch.setattr(R, '_detectors', lambda *a: dets)
    with pytest.raises(AssertionError, match='uneven detector days'):
        R.score_market('X', challenger=False)


def test_data_checks_refuse_a_changed_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prices = regime_prices([[0.98, 0.02], [0.05, 0.95]], [0.005, 0.02], '2000-01-03', 300, 1)[0]
    prices.to_parquet(tmp_path / 'X.parquet')
    monkeypatch.setattr(R, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(R, 'load_prices', lambda t: pd.read_parquet(tmp_path / f'{t}.parquet'))
    record = tmp_path / 'checks.csv'
    R.data_checks(('X',), record).to_csv(record, index=False)
    R.data_checks(('X',), record)  # unchanged file: fine
    prices.iloc[:-1].to_parquet(tmp_path / 'X.parquet')
    with pytest.raises(SystemExit, match='changed'):
        R.data_checks(('X',), record)
