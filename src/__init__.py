"""ML Reactor Predictor - source package.

Modules
-------
config          : central configuration (paths, seed, CV, tuning knobs)
utils           : logging setup, seeding, data loading helpers
preprocessing   : cleaning, imputation, encoding, scaling
feature_engineering : domain + interaction + polynomial features, selection
train           : CV benchmarking, Optuna tuning, best-model persistence
evaluate        : regression metrics, residual / fit / learning-curve plots
predict         : best-model loading and submission generation
"""

from .config import config, Config  # noqa: F401
