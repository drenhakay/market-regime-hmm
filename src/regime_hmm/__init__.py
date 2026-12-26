"""
A hidden Markov model alert for high-volatility regimes in equity indices, with a scikit-learn
style API. The volatility-forecasting tools come from a study that was closed as a negative result.
"""

from importlib.metadata import version

from regime_hmm.data import FEATURE_SETS, FeatureSet, load_prices
from regime_hmm.model import RegimeHMM, WalkForwardResult, walk_forward

__all__ = [
    'FEATURE_SETS',
    'FeatureSet',
    'RegimeHMM',
    'WalkForwardResult',
    'load_prices',
    'walk_forward',
]
__version__ = version('regime-hmm')
