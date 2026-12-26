"""
Regenerate the crisis alert's tables: the frozen alert over 5 seed sets and every rival detector,
each scored against the price-only crisis benchmark.

Run from the repo root:
  python alert/reproduce.py            development markets, plus the one challenger model
  python alert/reproduce.py --holdout  the final test on markets never used in development,
                                       with every rule fixed before they were loaded: run once,
                                       reported whatever it shows
The final test, fixed before any of its markets was loaded:
  markets   counted: Nasdaq-100, Nikkei 225, Hang Seng, Bovespa (the alert is claimed for equity
            indices only); reported but not counted: Ethereum, gold
  verdict   per market, against crises of 10 or more days (events.vol_episodes): the alert fails
            if a rival misses no more crises, enters no later, has no more false alarms, is
            strictly better on one of these, and is in crisis no more often (alert.frontier); a
            market with fewer than 5 crises gets no verdict and is outside the model's scope;
            missing every crisis is a fail
  claim     holds if the alert passes at least 3 counted markets
  rivals    Vol20, one-day range, EWMA, EWMA range and GJR-GARCH threshold rules over QUANTILES,
            Vol20 OR range rules, the Hamilton switching model, jump models over PENALTIES
  reported  never part of the verdict: the base rate (rivals that would pass the same rule), a
            matched comparison at the alert's false-alarm rate, crises of 5 and 20 days, other
            benchmark thresholds and a close-to-close benchmark, clipped entry lags and their spread,
            and calibration of the crisis probability
Prices are downloaded one market at a time and fingerprinted before any model is fitted; a later
run refuses to start if a price file changed. Model runs are cached in data/alert/, so a second
run only re-scores. Tables go to alert/results/, and each market's daily outputs (benchmark crisis
days, the alert's probability and call per seed, every rival's call) to alert/results/daily/, so
the tables can be re-scored without prices or refitting.
"""

import os

# one BLAS thread per process; the runs are spread over processes instead
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')

import hashlib
import importlib.util
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from regime_hmm.alert import (
    CHALLENGER,
    FEATURES,
    SEEDS,
    calibrated_p_crisis,
    frontier,
    run_alert,
)
from regime_hmm.comparators import (
    PENALTIES,
    QUANTILES,
    ewma_range_vol,
    ewma_vol,
    gjr_vol,
    hamilton_alert,
    jump_alert,
    parkinson_vol,
    threshold_alert,
    vol20,
)
from regime_hmm.data import DATA_DIR, clean_ohlc, clean_ticker, load_prices
from regime_hmm.events import reliability, seed_scorecard, vol_episodes
from regime_hmm.scorecard import refit_dates

MARKETS = ('^GSPC', '^FTSE', 'BTC-USD', 'TLT')
# the final test: equity indices counted, two other asset classes reported only
COUNTED = ('^NDX', '^N225', '^HSI', '^BVSP')
CHECKS = ('ETH-USD', 'GLD')
# fewest walk-forward days before 2019 to fit the calibration map
MIN_CALIBRATION_DAYS = 250
# crisis lengths for the sensitivity check, reported only; the verdict uses 10 days
SENSITIVITY_LENGTHS = (5, 20)
# other crisis benchmarks for the sensitivity check, reported only, all at the 10-day length
SENSITIVITY_BENCHMARKS = ('range q=0.8', 'range q=0.95', 'close-to-close q=0.9')
# fewest scored crises for a market to get a verdict; below it the market is outside the scope
MIN_EPISODES = 5
# single-measure threshold rules, for the matched comparison
FAMILIES = (
    'Vol20 rule',
    'range rule',
    'EWMA vol rule',
    'EWMA range vol rule',
    'GJR-GARCH vol rule',
)
# the 'Vol20 OR range' rivals: Vol20 rule quantiles x range rule quantiles
OR_GRID = ((0.80, 0.85, 0.90), (0.95, 0.975))
# calibration maps are learned before this date and scored from it; the challenger was judged on
# S&P from this date and Bitcoin
SPLIT = pd.Timestamp('2019-01-01')
CACHE = DATA_DIR / 'alert'
OUT = Path(__file__).parent / 'results'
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
        'EWMA range vol rule': ewma_range_vol(prices),
        'GJR-GARCH vol rule': read('gjr_0')['measure'],
    }
    for name, m in measures.items():
        for q in QUANTILES:
            out[(name, f'q={q}')] = {0: threshold_alert(m, q, start)}
    for qv in OR_GRID[0]:
        for qr in OR_GRID[1]:
            v = out[('Vol20 rule', f'q={qv}')][0]
            r = out[('range rule', f'q={qr}')][0].reindex(v.index, fill_value=False)
            out[('Vol20 OR range rule', f'q={qv} or q={qr}')] = {0: v | r}
    for p in PENALTIES:
        out[('jump model', f'penalty={p:g}')] = {0: read(f'jump_{p}')['alert']}
    return out


def _windows(
    first: pd.Timestamp, since: pd.Timestamp | None
) -> list[tuple[str, pd.Timestamp, pd.Timestamp | None]]:
    # every market is scored as one period; since is only for regenerating the challenger verdict
    if since is not None:
        return [(f'from {since.year}', since, None)]
    return [('all', first, None)]


def _benchmark(prices: pd.DataFrame, min_len: int, kind: str) -> pd.Series:
    if kind == 'close-to-close q=0.9':
        return vol_episodes(prices, min_len=min_len, daily=np.log(prices['Close']).diff().abs())
    return vol_episodes(prices, min_len=min_len, q=float(kind.split('=')[1]))


def _cut(s: pd.Series, start: pd.Timestamp, end: pd.Timestamp | None) -> pd.Series:
    s = s[s.index >= start]
    return s if end is None else s[s.index < end]


def score_market(
    ticker: str,
    challenger: bool,
    min_len: int = 10,
    benchmark: str = 'range q=0.9',
    since: pd.Timestamp | None = None,
) -> pd.DataFrame:
    prices = _prices(ticker)
    bench = _benchmark(prices, min_len, benchmark)
    dets = _detectors(ticker, prices, challenger)
    # every detector is scored on the days all of them cover
    first = max(next(iter(runs.values())).index[0] for runs in dets.values())
    rows = []
    for window, start, end in _windows(first, since):
        days = [_cut(s, start, end).index for runs in dets.values() for s in runs.values()]
        assert all(d.equals(days[0]) for d in days), f'{ticker} {window}: uneven detector days'
    for (name, setting), runs in dets.items():
        for window, start, end in _windows(first, since):
            table, lags, _ = seed_scorecard(runs, bench, start=start, end=end)
            seeds = table.drop(index=['range', 'mean'])
            rows.append(
                {
                    'market': ticker,
                    'benchmark': benchmark,
                    'crisis min length': min_len,
                    'window': window,
                    'detector': name,
                    'setting': setting,
                    'seeds': len(seeds),
                    'episodes': lags.shape[1],
                    'missed (max)': seeds['missed'].max(),
                    'median entry lag (mean)': seeds['median entry'].mean(),
                    # reported only: how much the entry lag varies from crisis to crisis
                    'entry lag std (mean)': lags.std(axis=1).mean(),
                    # reported only: lags from spells carried over from an earlier crisis capped
                    'median entry lag clipped at -10 (mean)': lags.clip(lower=-10)
                    .median(axis=1)
                    .mean(),
                    'entry lag std clipped at -10 (mean)': lags.clip(lower=-10).std(axis=1).mean(),
                    'false alarms per year (mean)': seeds['false alarms per year'].mean(),
                    'false alarms per year (min)': seeds['false alarms per year'].min(),
                    'false alarms per year (max)': seeds['false alarms per year'].max(),
                    'false-alarm days per year (mean)': seeds['false-alarm days per year'].mean(),
                    'flips per year (mean)': seeds['flips per year'].mean(),
                    'crisis % (mean)': seeds['crisis %'].mean(),
                }
            )
    return pd.DataFrame(rows)


def daily_outputs(ticker: str, challenger: bool) -> pd.DataFrame:
    # one row per day from the first refit; 1/0 for calls, so the file compresses well
    prices = _prices(ticker)
    cols = {'benchmark crisis': vol_episodes(prices).astype(int)}
    for s in SEEDS:
        run = pd.read_parquet(_path(ticker, f'frozen_{s}'))
        cols[f'HMM seed {s} p_crisis'] = run['p_crisis']
        cols[f'HMM seed {s} alert'] = run['alert'].astype(int)
    for (name, setting), runs in _detectors(ticker, prices, challenger).items():
        if name == 'HMM alert (frozen)':
            continue
        for s, alerts in runs.items():
            label = ' '.join(x for x in (name, setting, f'seed {s}' if len(runs) > 1 else '') if x)
            cols[label] = alerts.astype(int)
    table = pd.DataFrame(cols)
    return table[table.index >= cols['HMM seed 0 alert'].index[0]]


def challenger_verdict(scores: pd.DataFrame) -> pd.DataFrame:
    """
    The challenger replaces the frozen alert only if, on S&P from 2019 and on Bitcoin, it misses
    no crisis, enters no later, and its worst false-alarm rate is below the frozen alert's best.
    """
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


def _verdict(table: pd.DataFrame, model: str) -> tuple[str, pd.DataFrame]:
    # too few crises gives no verdict; missing every crisis fails; otherwise the frontier rule
    ref = table[table['detector'] == model].iloc[0]
    beaten_by = frontier(table, hmm=model)
    if ref['episodes'] < MIN_EPISODES:
        return 'no verdict', beaten_by
    if ref['missed (max)'] == ref['episodes']:
        return 'fail', beaten_by
    return ('pass' if beaten_by.empty else 'fail'), beaten_by


def frontier_verdict(scores: pd.DataFrame) -> pd.DataFrame:
    """The final test's verdict per market and window, and which rivals beat the frozen alert."""
    rows = []
    for (market, window), table in scores.groupby(['market', 'window'], sort=False):
        table = table[table['detector'] != 'HMM alert (range-vol challenger)']
        verdict, beaten_by = _verdict(table, 'HMM alert (frozen)')
        rows.append(
            {
                'market': market,
                'window': window,
                'counted': market in COUNTED,
                'episodes': int(table['episodes'].iloc[0]),
                'rivals': len(table) - 1,
                'verdict': verdict,
                'beaten by': '; '.join(beaten_by['detector'] + ' ' + beaten_by['setting']),
            }
        )
    return pd.DataFrame(rows)


def base_rate(scores: pd.DataFrame) -> pd.DataFrame:
    """Reported only: the verdict each rival would get under the same rule (the base rate)."""
    rows = []
    for (market, window), table in scores.groupby(['market', 'window'], sort=False):
        table = table[table['detector'] != 'HMM alert (range-vol challenger)']
        named = table.assign(detector=(table['detector'] + ' ' + table['setting']).str.strip())
        for model in named['detector']:
            verdict, _ = _verdict(named, model)
            rows.append({'market': market, 'window': window, 'detector': model, 'verdict': verdict})
    return pd.DataFrame(rows)


def matched(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Reported only: each threshold family's entry lag and misses interpolated over its
    quantile grid at the alert's false-alarm rate. Lead is the family's lag minus the alert's, so
    positive means the alert enters earlier. Outside the family's false-alarm range it is blank.
    """
    rows = []
    fa = 'false alarms per year (mean)'
    for (market, window), table in scores.groupby(['market', 'window'], sort=False):
        ref = table[table['detector'] == 'HMM alert (frozen)'].iloc[0]
        for family in FAMILIES:
            fam = table[table['detector'] == family].sort_values(fa)
            inside = fam[fa].min() <= ref[fa] <= fam[fa].max()
            entry = (
                np.interp(ref[fa], fam[fa], fam['median entry lag (mean)']) if inside else np.nan
            )
            missed = np.interp(ref[fa], fam[fa], fam['missed (max)']) if inside else np.nan
            rows.append(
                {
                    'market': market,
                    'window': window,
                    'family': family,
                    'alert false alarms per year': ref[fa],
                    'family entry lag': entry,
                    'alert entry lag': ref['median entry lag (mean)'],
                    'alert lead (days)': entry - ref['median entry lag (mean)'],
                    'family missed': missed,
                    'alert missed (max)': ref['missed (max)'],
                }
            )
    return pd.DataFrame(rows)


def data_checks(markets: tuple[str, ...], path: Path) -> pd.DataFrame:
    """
    Download each market one at a time (load_prices caches it) and fingerprint the file, before any
    model is fitted. If fingerprints were recorded before, refuse to go on when one has changed.
    """
    rows = []
    for t in markets:
        prices = load_prices(t)
        digest = hashlib.sha256((DATA_DIR / f'{t}.parquet').read_bytes()).hexdigest()
        _, report = clean_ohlc(prices)
        gap_days = prices.index.to_series().diff().dt.days
        rows.append(
            {
                'market': t,
                'sha256': digest,
                'first': prices.index[0].date(),
                'last': prices.index[-1].date(),
                **report,
                'gaps over 10 days': int((gap_days > 10).sum()),
                'longest gap (days)': int(gap_days.max()),
                'unchanged closes': int((prices['Close'].diff() == 0).sum()),
            }
        )
    table = pd.DataFrame(rows)
    # data flags fixed before any final-test market was loaded: reported, the market is not dropped
    table['flag: zero range over 1%'] = table['zero range kept'] > 0.01 * table['rows']
    table['flag: gap over 10 days'] = table['gaps over 10 days'] > 0
    if path.exists():
        old = pd.read_csv(path)
        if 'sha256' in old:
            known = old.set_index('market')['sha256']
            changed = [t for t, d in zip(table['market'], table['sha256']) if known.get(t, d) != d]
            if changed:
                raise SystemExit(f'price files changed since they were fingerprinted: {changed}')
    return table


def main(holdout: bool) -> None:
    if importlib.util.find_spec('jumpmodels') is None:
        raise SystemExit("the jump model is a counted rival: install it with pip install '.[jump]'")
    markets = COUNTED + CHECKS if holdout else MARKETS
    tag = 'holdout_' if holdout else ''
    OUT.mkdir(exist_ok=True)
    data = data_checks(markets, OUT / f'{tag}data_checks.csv')
    data.to_csv(OUT / f'{tag}data_checks.csv', index=False)
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=os.nice, initargs=(15,)) as pool:
        list(pool.map(_task, _jobs(markets, challenger=not holdout)))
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
    bench_scores = pd.concat(
        [
            score_market(t, challenger=False, benchmark=b)
            for b in SENSITIVITY_BENCHMARKS
            for t in markets
        ]
    )
    bench_verdict = pd.concat(
        [
            frontier_verdict(g).assign(benchmark=b)
            for b, g in bench_scores.groupby('benchmark', sort=False)
        ]
    )
    bench_verdict.to_csv(OUT / f'{tag}sensitivity_benchmark_frontier.csv', index=False)
    rates = base_rate(scores)
    rates.to_csv(OUT / f'{tag}base_rate.csv', index=False)
    lead = matched(scores)
    lead.to_csv(OUT / f'{tag}matched_comparison.csv', index=False, float_format='%.3f')
    if not holdout:
        # the challenger was judged on S&P from 2019 and Bitcoin, so that window is scored here only
        sp_2019 = score_market('^GSPC', challenger=True, since=SPLIT)
        chal = pd.concat([sp_2019, scores[scores['market'] == 'BTC-USD']])
        challenger_verdict(chal).to_csv(OUT / 'challenger_verdict.csv', index=False)
    (OUT / 'daily').mkdir(exist_ok=True)
    for t in markets:
        daily_outputs(t, challenger=not holdout).to_csv(
            OUT / 'daily' / f'{tag}{clean_ticker(t)}.csv.gz',
            float_format='%.6f',
            index_label='date',
        )
    results = [(t, calibration(t)) for t in markets]
    kept = [r for _, r in results if r is not None]
    pd.concat([t for t, _ in kept]).to_csv(
        OUT / f'{tag}calibration_reliability.csv', index=False, float_format='%.3f'
    )
    pd.DataFrame([b for _, b in kept]).to_csv(
        OUT / f'{tag}calibration_brier.csv', index=False, float_format='%.4f'
    )
    print(data.drop(columns='sha256').to_string(index=False))
    print(verdict.to_string(index=False))
    print(sens_verdict.to_string(index=False))
    print(bench_verdict.to_string(index=False))
    print(lead.groupby(['market', 'window'], sort=False)['alert lead (days)'].mean().round(2))
    if holdout:
        counted = verdict[verdict['counted']]
        tested = counted[counted['verdict'] != 'no verdict']
        passes = int((tested['verdict'] == 'pass').sum())
        print(
            f'equity claim: passes {passes} of {len(tested)} counted markets with a verdict '
            f'({len(counted) - len(tested)} outside the model scope); holds if at least 3'
        )
        # base rate: rivals that would also pass at least 3 counted markets
        mine = rates[rates['market'].isin(COUNTED)]
        wins = mine[mine['verdict'] == 'pass'].groupby('detector').size()
        print(f'rivals that would also pass at least 3: {int((wins >= 3).sum())}')


if __name__ == '__main__':
    main(holdout='--holdout' in sys.argv[1:])
