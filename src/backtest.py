from __future__ import annotations

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from itertools import groupby

from src.hmm import fit_hmm, label_states
from src.data import FEATURE_COLS


def _filtered_probs(model: GaussianHMM, X_seq: np.ndarray, n_past: int) -> np.ndarray:
    """
    Forward filter: the state at row i uses only rows 0..i (no backward pass).

    One log-space forward pass over X_seq; returns P(state | rows 0..i).
    """
    framelogprob = model._compute_log_likelihood(X_seq)          # (T, K) emission log-probs
    # zero probs give -inf, which is fine
    with np.errstate(divide='ignore'):
        log_startprob = np.log(model.startprob_)
        log_transmat = np.log(model.transmat_)

    T = framelogprob.shape[0]
    alpha = np.empty_like(framelogprob)
    alpha[0] = log_startprob + framelogprob[0]                   # P(z_0, x_0)
    for i in range(1, T):
        # alpha[i, j] = logsumexp_k(alpha[i-1, k] + log P(k -> j)) + emission log-prob[i, j]
        alpha[i] = logsumexp(alpha[i - 1][:, None] + log_transmat, axis=0) + framelogprob[i]

    return np.exp(alpha[n_past:] - logsumexp(alpha[n_past:], axis=1, keepdims=True))


def walk_forward_states(X: np.ndarray,
                        dates: pd.DatetimeIndex,
                        min_train: int = 1000,
                        step: int = 21,
                        n_states: int = 3,
                        stickiness: float = 0.0,
                        seed: int = 0,
                        rank_col: int = FEATURE_COLS.index('Vol20'),
                        ret_col: int = FEATURE_COLS.index('Return'),
                        return_params: bool = False
                        ) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """
    Expanding-window walk-forward state inference.

    Each model is fit on X[:t] and forward-filters the next `step` days, with its states
    re-ranked by the mean of column rank_col; t then moves forward and the model is refit.
    Ranked states, probabilities and next-day return forecast (mu, sigma) as a DataFrame
    indexed by date.

    With return_params, also return a dict of each refit's parameters in ranked state order,
    keyed by refit_date.
    """
    pieces = []
    means = []
    transmat = []
    covars = []
    startprob = []
    refit_date = []

    t = min_train
    while t < len(X):
        model = fit_hmm(X[:t], n_states=n_states, stickiness=stickiness, seed=seed)
        mapping = label_states(model, rank_col)                  # raw -> vol rank, this fit
        end = min(t + step, len(X))
        # one forward pass over past + new block; filtered probs for days t..end-1
        probs = _filtered_probs(model, X[:end], n_past=t)
        # same mapping as an array, for indexing
        lut = np.array([mapping[k] for k in range(n_states)])
        order = np.argsort(lut)                                  # rank -> raw column
        ranked = probs[:, order]
        state = ranked.argmax(axis=1)
        # P(state tomorrow | data to today), raw order
        weights = probs @ model.transmat_
        mu_k = model.means_[:, ret_col]
        var_k = model.covars_[:, ret_col, ret_col]
        mu = weights @ mu_k
        sigma_sqr = weights @ (var_k + mu_k ** 2) - mu ** 2
        sigma = np.sqrt(sigma_sqr) / 100
        mu = mu / 100

        means.append(model.means_[order])
        transmat.append(model.transmat_[np.ix_(order, order)])
        covars.append(model.covars_[order])
        startprob.append(model.startprob_[order])
        refit_date.append(dates[t])

        frame = pd.DataFrame(ranked, index=dates[t:end], columns=[f'p{n}' for n in range(n_states)])
        frame['state'] = state
        frame['mu'] = mu
        frame['sigma'] = sigma
        pieces.append(frame)
        t = end

    frame = pd.concat(pieces).sort_index()

    if return_params:
        params = {
            'refit_date': pd.DatetimeIndex(refit_date),
            'transmat': np.array(transmat),
            'means': np.array(means),
            'covars': np.array(covars),
            'startprob': np.array(startprob)
        }
        return (frame, params)

    return frame


def overlay(states: pd.Series, next_day_ret: pd.Series, exposure_map: dict) -> pd.DataFrame:
    """
    Exposure for each day from its state, applied to the next-day return.

    Columns: exposure, strat_ret (exposure * next_day_ret) and equity (cumprod of
    1 + strat_ret), on the dates that states and next_day_ret share.
    """
    combined = pd.concat([states, next_day_ret], axis=1, join='inner')
    combined.columns = ['state', 'next_ret']
    combined['exposure'] = combined['state'].map(exposure_map)
    assert combined['exposure'].notna().all(), 'a state is missing from exposure_map'
    combined['strat_ret'] = combined['exposure'] * combined['next_ret']
    combined['equity'] = (1 + combined['strat_ret']).cumprod()
    return combined[['exposure', 'strat_ret', 'equity']]


def prob_overlay(probs: pd.DataFrame, next_day_ret: pd.Series, exposure_map: dict) -> pd.DataFrame:
    """
    Same as overlay() but exposure is the map weighted by the filtered probabilities.
    """
    combined = pd.concat([probs, next_day_ret], axis=1, join='inner')
    K = probs.shape[1]
    map_vec = np.array([exposure_map[k] for k in range(K)])
    # p0..pK-1 are vol-ranked, matching the map's keys 0..K-1
    combined['exposure'] = combined[probs.columns].to_numpy() @ map_vec
    combined['strat_ret'] = combined['exposure'] * combined['next_ret']
    combined['equity'] = (1 + combined['strat_ret']).cumprod()
    return combined[['exposure', 'strat_ret', 'equity']]


def baselines(next_day_ret: pd.Series) -> dict[str, pd.DataFrame]:
    """
    Baseline strategies on the same next-day returns: buy_and_hold (exposure 1.0),
    fixed_60 (0.6) and vol_target (expanding-std target over trailing 20d vol, capped at 1.5).

    One frame per baseline, with the same columns as overlay(): exposure, strat_ret, equity.
    """
    out = {}

    exposure = pd.Series(1.0, index=next_day_ret.index)
    strat_ret = exposure * next_day_ret
    equity = (1 + strat_ret).cumprod()
    out['buy_and_hold'] = pd.DataFrame({'exposure': exposure, 'strat_ret': strat_ret,
                                        'equity': equity})

    exposure = pd.Series(0.6, index=next_day_ret.index)
    strat_ret = exposure * next_day_ret
    equity = (1 + strat_ret).cumprod()
    out['fixed_60'] = pd.DataFrame({'exposure': exposure, 'strat_ret': strat_ret, 'equity': equity})

    # return realised on day t, known at the close of t
    daily_ret = next_day_ret.shift(1)
    trailing_vol = daily_ret.rolling(20).std()
    # expanding, so no full-sample look-ahead
    target_vol = daily_ret.expanding(min_periods=days_per_year(next_day_ret.index)).std()
    exposure = (target_vol / trailing_vol).clip(upper=1.5)
    strat_ret = exposure * next_day_ret
    equity = (1 + strat_ret).cumprod()
    out['vol_target'] = pd.DataFrame({'exposure': exposure, 'strat_ret': strat_ret,
                                      'equity': equity})
    return out


def metrics(strat_ret: pd.Series, exposure: pd.Series) -> dict:
    """
    Annualised return & vol, Sharpe, Sortino, max drawdown, drawdown duration (days),
    annual turnover.
    """
    # NaNs would be skipped by cumprod/std but still counted in n_days
    assert strat_ret.notna().all(), 'strat_ret contains NaN; restrict() to the OOS window first'
    equity = (1 + strat_ret).cumprod()
    n_days = len(strat_ret)
    days = days_per_year(strat_ret.index)

    ann_return = equity.iloc[-1] ** (days / n_days) - 1
    ann_vol = strat_ret.std() * np.sqrt(days)
    # Sharpe/Sortino use the arithmetic mean (CAGR would penalise higher-vol strategies)
    ann_mean = strat_ret.mean() * days
    sharpe = ann_mean / ann_vol

    # downside deviation over all days (positive days count as 0)
    downside_dev = np.sqrt((strat_ret.clip(upper=0) ** 2).mean()) * np.sqrt(days)
    sortino = ann_mean / downside_dev

    running_max = equity.cummax().clip(lower=1.0)                # 1.0 is the starting peak
    drawdown = equity / running_max - 1
    max_dd = drawdown.min()
    underwater = drawdown < 0
    runs = [len(list(grp)) for val, grp in groupby(underwater) if val]
    dd_duration = max(runs) if runs else 0

    annual_turnover = exposure.diff().abs().mean() * days

    return {
    "ann_return": ann_return, "ann_vol": ann_vol, "sharpe": sharpe,
    "sortino": sortino, "max_dd": max_dd, "dd_duration": dd_duration,
    "annual_turnover": annual_turnover,
}


def leakage_check(states: pd.Series, next_day_ret: pd.Series, exposure_map: dict) -> None:
    """
    Look-ahead check. Prints the overlay Sharpe with the states as they are and with the
    states shifted one day into the future. The shifted version is cheating, so it should be
    better; if it is not, the pipeline already has look-ahead.
    """
    honest = overlay(states, next_day_ret, exposure_map)
    honest_metrics = metrics(honest['strat_ret'], honest['exposure'])

    cheat_states = states.shift(-1)
    cheat_states.dropna(inplace=True)
    cheat = overlay(cheat_states, next_day_ret, exposure_map)
    cheat_metrics = metrics(cheat['strat_ret'], cheat['exposure'])

    print(f"honest Sharpe {honest_metrics['sharpe']:.3f} | "
          f"shifted Sharpe {cheat_metrics['sharpe']:.3f}")
    if cheat_metrics['sharpe'] <= honest_metrics['sharpe']:
        print('Warning: Potential look-ahead detected')
    else:
        print('No look-ahead detected')


def restrict(frame: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """
    Slice a strategy frame to `index` and restart its equity curve at 1 (used to put the
    baselines on the walk-forward OOS window after they are built on the full history).
    """
    out = frame.loc[index, ['exposure', 'strat_ret']].copy()
    assert not out.isna().any().any(), 'NaN inside the window (strategy warm-up not finished)'
    out['equity'] = (1 + out['strat_ret']).cumprod()
    return out


def apply_costs(strat_ret: pd.Series, exposure: pd.Series, cost_bps: float) -> pd.Series:
    """Strategy returns net of a proportional cost of cost_bps per unit of exposure traded."""
    traded = exposure.diff().abs()
    traded.iloc[0] = abs(exposure.iloc[0])                       # first day: pay to enter from 0
    return strat_ret - traded * cost_bps / 10_000


def sweep_exposure_maps(states: pd.Series, next_day_ret: pd.Series,
                        maps: dict[str, dict], cost_bps: float = 5.0) -> pd.DataFrame:
    """
    One row per exposure map, gross metrics plus Sharpe / return net of cost_bps.
    States are passed in so the walk-forward HMM is never refit per map.
    """
    rows = []
    for name, exposure_map in maps.items():
        res = overlay(states, next_day_ret, exposure_map)
        gross = metrics(res['strat_ret'], res['exposure'])
        net = metrics(apply_costs(res['strat_ret'], res['exposure'], cost_bps), res['exposure'])
        rows.append({'map': name, 'ann_return': gross['ann_return'], 'sharpe': gross['sharpe'],
                     'max_dd': gross['max_dd'], 'annual_turnover': gross['annual_turnover'],
                     'net_ann_return': net['ann_return'], 'net_sharpe': net['sharpe']})
    return pd.DataFrame(rows).set_index('map')


def days_per_year(index: pd.DatetimeIndex) -> int:
    """
    Calcs avg trading days in a year rounded.
    """
    years_spanned = (index[-1] - index[0]).days / 365.25
    rows_p_year = (len(index) - 1) / years_spanned
    return round(rows_p_year)
