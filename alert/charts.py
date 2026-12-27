"""
Draw the alert's chart for each test index from the daily outputs written by
alert/reproduce.py --holdout and the cached prices; nothing is refitted. Charts go to figures/.

Run from the repo root:
  python alert/charts.py
"""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from regime_hmm.data import DATA_DIR, clean_ticker
from regime_hmm.plots import plot_alert_vs_benchmark

MARKETS = {'^HSI': 'Hang Seng', '^N225': 'Nikkei 225', '^BVSP': 'Bovespa', '^NDX': 'Nasdaq-100'}
DAILY = DATA_DIR.parent / 'alert' / 'results' / 'daily'

if __name__ == '__main__':
    for ticker, name in MARKETS.items():
        daily = pd.read_csv(
            DAILY / f'holdout_{clean_ticker(ticker)}.csv.gz', index_col='date', parse_dates=True
        )
        close = pd.read_parquet(DATA_DIR / f'{ticker}.parquet')['Close']
        plt.close(plot_alert_vs_benchmark(daily, close, name, ticker))
        print('saved', f'figures/{clean_ticker(ticker)}_alert.png')
