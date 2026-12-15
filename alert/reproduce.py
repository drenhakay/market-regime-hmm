"""
Regenerate the crisis alert's development tables: the frozen alert and its one challenger over
5 seed sets, and every rival detector, each scored against the price-only crisis benchmark.

Run from the repo root:  python alert/reproduce.py
Model runs are cached in data/alert/, so a second run only re-scores. Tables go to alert/results/.
"""

import os

# one BLAS thread per process; the runs are spread over processes instead
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import importlib.util
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from regime_hmm.alert import CHALLENGER, FEATURES, SEEDS, calibrated_p_crisis, run_alert, score
from regime_hmm.comparators import (
    PENALTIES,
    QUANTILES,
    ewma_vol,
    gjr_vol,
    hamilton_alert,
    jump_alert,
    parkinson_vol,
    threshold_alert,
    vol20,
)
from regime_hmm.data import DATA_DIR, clean_ticker, load_prices
from regime_hmm.events import reliability, vol_episodes
from regime_hmm.scorecard import refit_dates

MARKETS = ('^GSPC', '^FTSE', 'BTC-USD', 'TLT')
SPLIT = pd.Timestamp('2019-01-01')  # S&P development before, already-used window from
CACHE = DATA_DIR / 'alert'
OUT = Path(__file__).parent / 'results'
HAS_JUMP = importlib.util.find_spec('jumpmodels') is not None
WORKERS = 4


def _path(ticker: str, name: str) -> Path:
    return CACHE / f'{clean_ticker(ticker)}_{name}.parquet'


def _task(job: tuple[str, str, float | int]) -> None:
    # one expensive run, cached; each job runs in its own process
    ticker, kind, arg = job
    name = f'{kind}_{arg}'
    if _path(ticker, name).exists():
        return
    warnings.filterwarnings('ignore')
    prices = load_prices(ticker)
    dates = refit_dates(prices, FEATURES, min_train=1000, step=21)
    if kind == 'frozen':
        out = run_alert(prices, seed=int(arg))[['p_crisis', 'alert']]
    elif kind == 'challenger':
        out = run_alert(prices, seed=int(arg), features=CHALLENGER)[['p_crisis', 'alert']]
    elif kind == 'hamilton':
        out = hamilton_alert(prices, dates).to_frame('alert')
    elif kind == 'gjr':
        out = gjr_vol(prices, dates).to_frame('measure')
    else:
        out = jump_alert(prices, dates, penalty=float(arg)).to_frame('alert')
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(_path(ticker, name))


def _jobs() -> list[tuple[str, str, float | int]]:
    jobs = []
    for ticker in MARKETS:
        jobs += [(ticker, 'frozen', s) for s in SEEDS] + [(ticker, 'challenger', s) for s in SEEDS]
        jobs += [(ticker, 'hamilton', 0), (ticker, 'gjr', 0)]
        if HAS_JUMP:
            jobs += [(ticker, 'jump', p) for p in PENALTIES]
    return jobs


def _detectors(ticker: str, prices: pd.DataFrame) -> dict[tuple[str, str], dict[int, pd.Series]]:
    # every detector as {seed: True/False alerts}; single-run detectors use seed 0
    dates = refit_dates(prices, FEATURES, min_train=1000, step=21)
    start = dates[0]
    read = lambda name: pd.read_parquet(_path(ticker, name))
    out = {
        ('HMM alert (frozen)', ''): {s: read(f'frozen_{s}')['alert'] for s in SEEDS},
        ('HMM alert (range-vol challenger)', ''): {
            s: read(f'challenger_{s}')['alert'] for s in SEEDS
        },
        ('Hamilton switching model', ''): {0: read('hamilton_0')['alert']},
    }
    measures = {
        'Vol20 rule': vol20(prices),
        'range rule': parkinson_vol(prices),
        'EWMA vol rule': ewma_vol(prices),
        'GJR-GARCH vol rule': read('gjr_0')['measure'],
    }
    for name, m in measures.items():
        for q in QUANTILES:
            out[(name, f'q={q}')] = {0: threshold_alert(m, q, start)}
    if HAS_JUMP:
        for p in PENALTIES:
            out[('jump model', f'penalty={p:g}')] = {0: read(f'jump_{p}')['alert']}
    return out


def _windows(ticker: str, first: pd.Timestamp) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    if ticker == '^GSPC':
        return [('to 2018', first, SPLIT), ('from 2019', SPLIT, None)]
    return [('all', first, None)]


def score_market(ticker: str) -> pd.DataFrame:
    prices = load_prices(ticker)
    bench = vol_episodes(prices)
    dets = _detectors(ticker, prices)
    # every detector is scored on the days all of them cover
    first = max(next(iter(runs.values())).index[0] for runs in dets.values())
    rows = []
    for (name, setting), runs in dets.items():
        for window, start, end in _windows(ticker, first):
            table = score(runs, bench, start=start, end=end)
            seeds = table.drop(index=['range', 'mean'])
            rows.append(
                {
                    'market': ticker,
                    'window': window,
                    'detector': name,
                    'setting': setting,
                    'seeds': len(seeds),
                    'missed (max)': seeds['missed'].max(),
                    'median entry lag (mean)': seeds['median entry'].mean(),
                    'false alarms per year (mean)': seeds['false alarms per year'].mean(),
                    'false alarms per year (min)': seeds['false alarms per year'].min(),
                    'false alarms per year (max)': seeds['false alarms per year'].max(),
                    'false-alarm days per year (mean)': seeds['false-alarm days per year'].mean(),
                    'flips per year (mean)': seeds['flips per year'].mean(),
                    'crisis % (mean)': seeds['crisis %'].mean(),
                }
            )
    return pd.DataFrame(rows)


def challenger_verdict(scores: pd.DataFrame) -> pd.DataFrame:
    """Prereg entries 111 and 112: judged on S&P from 2019 and Bitcoin."""
    rows = []
    for market, window in (('^GSPC', 'from 2019'), ('BTC-USD', 'all')):
        sub = scores[(scores['market'] == market) & (scores['window'] == window)].set_index(
            'detector'
        )
        frozen = sub.loc['HMM alert (frozen)']
        chal = sub.loc['HMM alert (range-vol challenger)']
        rows.append(
            {
                'market': market,
                'window': window,
                'no missed episode': chal['missed (max)'] == 0,
                'entry no later': chal['median entry lag (mean)']
                <= frozen['median entry lag (mean)'],
                'fewer false alarms, outside range': chal['false alarms per year (max)']
                < frozen['false alarms per year (min)'],
            }
        )
    table = pd.DataFrame(rows)
    table['passes'] = table[
        ['no missed episode', 'entry no later', 'fewer false alarms, outside range']
    ].all(axis=1)
    return table


def calibration(ticker: str) -> tuple[pd.DataFrame, dict]:
    # frozen alert, seed 0: raw and calibrated P(crisis) against benchmark days from 2019
    prices = load_prices(ticker)
    p = pd.read_parquet(_path(ticker, f'frozen_{SEEDS[0]}'))['p_crisis']
    cal = calibrated_p_crisis(p, prices)
    outcome = vol_episodes(prices).reindex(cal.index).astype(float)
    base = vol_episodes(prices[prices.index < SPLIT]).reindex(p.index[p.index < SPLIT]).mean()
    brier = {
        'market': ticker,
        'Brier raw': float(((p[cal.index] - outcome) ** 2).mean()),
        'Brier calibrated': float(((cal - outcome) ** 2).mean()),
        'Brier base rate': float(((base - outcome) ** 2).mean()),
    }
    table = reliability(cal, outcome).reset_index().assign(market=ticker)
    return table, brier


def main() -> None:
    jobs = _jobs()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=os.nice, initargs=(15,)) as pool:
        list(pool.map(_task, jobs))
    OUT.mkdir(exist_ok=True)
    scores = pd.concat([score_market(t) for t in MARKETS], ignore_index=True)
    scores.to_csv(OUT / 'detectors.csv', index=False, float_format='%.3f')
    verdict = challenger_verdict(scores)
    verdict.to_csv(OUT / 'challenger_verdict.csv', index=False)
    tables, briers = zip(*(calibration(t) for t in MARKETS))
    pd.concat(tables).to_csv(OUT / 'calibration_reliability.csv', index=False, float_format='%.3f')
    pd.DataFrame(briers).to_csv(OUT / 'calibration_brier.csv', index=False, float_format='%.4f')
    print(verdict.to_string(index=False))
    if not HAS_JUMP:
        print("jump model skipped: install it with pip install '.[jump]'")


if __name__ == '__main__':
    main()
