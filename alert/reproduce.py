"""
Regenerate the crisis alert's tables: the frozen alert over 5 seed sets and every rival detector,
each scored against the price-only crisis benchmark.

Run from the repo root:
  python alert/reproduce.py            development markets, plus the one preregistered challenger
  python alert/reproduce.py --holdout  the final test on markets never used in development
                                       (prereg entry 114): run once, reported whatever it shows
Model runs are cached in data/alert/, so a second run only re-scores. Tables go to alert/results/.
"""

import os

# one BLAS thread per process; the runs are spread over processes instead
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import importlib.util
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from regime_hmm.alert import (
    CHALLENGER,
    FEATURES,
    SEEDS,
    calibrated_p_crisis,
    frontier,
    run_alert,
    score,
)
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
from regime_hmm.data import DATA_DIR, clean_ohlc, clean_ticker, load_prices
from regime_hmm.events import reliability, vol_episodes
from regime_hmm.scorecard import refit_dates

MARKETS = ('^GSPC', '^FTSE', 'BTC-USD', 'TLT')
# the final test: equity indices counted, two other asset classes reported only
COUNTED = ('^NDX', '^N225', '^HSI', '^BVSP')
CHECKS = ('ETH-USD', 'GLD')
# fewest walk-forward days before 2019 to fit the calibration map
MIN_CALIBRATION_DAYS = 250
# crisis lengths for the sensitivity check (prereg entry 116); the verdict uses 10 days
SENSITIVITY_LENGTHS = (5, 20)
SPLIT = pd.Timestamp('2019-01-01')  # S&P development before, already-used window from
CACHE = DATA_DIR / 'alert'
OUT = Path(__file__).parent / 'results'
HAS_JUMP = importlib.util.find_spec('jumpmodels') is not None
WORKERS = 4


def _path(ticker: str, name: str) -> Path:
    return CACHE / f'{clean_ticker(ticker)}_{name}.parquet'


def _prices(ticker: str) -> pd.DataFrame:
    # the same fixed cleaning rule for every market (the development data needs none)
    return clean_ohlc(load_prices(ticker))[0]


def _task(job: tuple[str, str, float | int]) -> None:
    # one expensive run, cached; each job runs in its own process
    ticker, kind, arg = job
    name = f'{kind}_{arg}'
    if _path(ticker, name).exists():
        return
    warnings.filterwarnings('ignore')
    prices = _prices(ticker)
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


def _jobs(markets: tuple[str, ...], challenger: bool) -> list[tuple[str, str, float | int]]:
    jobs = []
    for ticker in markets:
        jobs += [(ticker, 'frozen', s) for s in SEEDS]
        if challenger:
            jobs += [(ticker, 'challenger', s) for s in SEEDS]
        jobs += [(ticker, 'hamilton', 0), (ticker, 'gjr', 0)]
        if HAS_JUMP:
            jobs += [(ticker, 'jump', p) for p in PENALTIES]
    return jobs


def _detectors(
    ticker: str, prices: pd.DataFrame, challenger: bool
) -> dict[tuple[str, str], dict[int, pd.Series]]:
    # every detector as {seed: True/False alerts}; single-run detectors use seed 0
    dates = refit_dates(prices, FEATURES, min_train=1000, step=21)
    start = dates[0]
    read = lambda name: pd.read_parquet(_path(ticker, name))
    out = {
        ('HMM alert (frozen)', ''): {s: read(f'frozen_{s}')['alert'] for s in SEEDS},
        ('Hamilton switching model', ''): {0: read('hamilton_0')['alert']},
    }
    if challenger:
        out[('HMM alert (range-vol challenger)', '')] = {
            s: read(f'challenger_{s}')['alert'] for s in SEEDS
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


def score_market(ticker: str, challenger: bool, min_len: int = 10) -> pd.DataFrame:
    prices = _prices(ticker)
    bench = vol_episodes(prices, min_len=min_len)
    dets = _detectors(ticker, prices, challenger)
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
                    'crisis min length': min_len,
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


def calibration(ticker: str) -> tuple[pd.DataFrame, dict] | None:
    # frozen alert, seed 0: raw and calibrated P(crisis) against benchmark days from 2019
    prices = _prices(ticker)
    p = pd.read_parquet(_path(ticker, f'frozen_{SEEDS[0]}'))['p_crisis']
    if (p.index < SPLIT).sum() < MIN_CALIBRATION_DAYS:
        return None  # too little history before 2019 to learn the map (Ethereum)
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


def frontier_verdict(scores: pd.DataFrame) -> pd.DataFrame:
    """Prereg entry 114, per market and window: which rivals beat the frozen alert."""
    rows = []
    for (market, window), table in scores.groupby(['market', 'window'], sort=False):
        table = table[table['detector'] != 'HMM alert (range-vol challenger)']
        beaten_by = frontier(table)
        rows.append(
            {
                'market': market,
                'window': window,
                'counted': market in COUNTED,
                'passes': beaten_by.empty,
                'beaten by': '; '.join(beaten_by['detector'] + ' ' + beaten_by['setting']),
            }
        )
    return pd.DataFrame(rows)


def main(holdout: bool) -> None:
    markets = COUNTED + CHECKS if holdout else MARKETS
    tag = 'holdout_' if holdout else ''
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=os.nice, initargs=(15,)) as pool:
        list(pool.map(_task, _jobs(markets, challenger=not holdout)))
    OUT.mkdir(exist_ok=True)
    data = pd.DataFrame([{'market': t, **clean_ohlc(load_prices(t))[1]} for t in markets])
    data.to_csv(OUT / f'{tag}data_checks.csv', index=False)
    scores = pd.concat([score_market(t, challenger=not holdout) for t in markets])
    scores.to_csv(OUT / f'{tag}detectors.csv', index=False, float_format='%.3f')
    verdict = frontier_verdict(scores)
    verdict.to_csv(OUT / f'{tag}frontier.csv', index=False)
    # reported only: does the verdict depend on how long a crisis must last?
    sens = pd.concat(
        [score_market(t, challenger=False, min_len=n) for n in SENSITIVITY_LENGTHS for t in markets]
    )
    sens.to_csv(OUT / f'{tag}sensitivity_detectors.csv', index=False, float_format='%.3f')
    sens_verdict = pd.concat(
        [
            frontier_verdict(g).assign(**{'crisis min length': n})
            for n, g in sens.groupby('crisis min length')
        ]
    )
    sens_verdict.to_csv(OUT / f'{tag}sensitivity_frontier.csv', index=False)
    if not holdout:
        challenger_verdict(scores).to_csv(OUT / 'challenger_verdict.csv', index=False)
    results = [(t, calibration(t)) for t in markets]
    kept = [r for _, r in results if r is not None]
    pd.concat([t for t, _ in kept]).to_csv(
        OUT / f'{tag}calibration_reliability.csv', index=False, float_format='%.3f'
    )
    pd.DataFrame([b for _, b in kept]).to_csv(
        OUT / f'{tag}calibration_brier.csv', index=False, float_format='%.4f'
    )
    print(data.to_string(index=False))
    print(verdict.to_string(index=False))
    print(sens_verdict.to_string(index=False))
    if holdout:
        counted = verdict[verdict['counted']]
        print(
            f'equity claim: passes {int(counted["passes"].sum())} of {len(counted)} '
            f'(holds if at least 3)'
        )
    if not HAS_JUMP:
        print("jump model skipped: install it with pip install '.[jump]'")


if __name__ == '__main__':
    main(holdout='--holdout' in sys.argv[1:])
