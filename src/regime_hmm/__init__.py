"""
Volatility forecaster built on a hidden Markov model, with a scikit-learn style API.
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
