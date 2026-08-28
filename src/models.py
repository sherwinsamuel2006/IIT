"""Custom regressors used by the training pipeline.

``ZeroHurdle`` addresses the project's central modelling challenge: the
reaction-yield target is heavily zero-inflated (~25% of rows are exactly
zero -- the reaction never ignited, or fully over-reacted). A single
continuous regressor must stretch one function from 0 to ~100, so it
produces large errors on exactly-zero rows. The hurdle decomposes the task:
first classify *does the reaction produce any product*, then regress the
magnitude only for positive rows.

``ClipRegressor`` enforces the physical yield bounds [0, 100] so predictions
can never leave the physically meaningful range.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

__all__ = ["ZeroHurdle", "ClipRegressor"]


class ZeroHurdle(BaseEstimator, RegressorMixin):
    """Two-stage zero-inflated regression (hurdle / two-part model).

    Stage 1 -- ``classifier``      : learned on binary (y == 0) -> decides
                                     which rows get an exact 0 prediction.
    Stage 2 -- ``regressor``       : learned on the strictly-positive rows
                                     -> predicts the magnitude of a success.

    Parameters
    ----------
    classifier : estimator
        Binary classifier with ``predict`` and ``fit`` (zero vs positive).
        Must support a 2-class target where 1 == "zero yield".
    regressor : estimator
        Regressor trained on positive targets only.
    """

    def __init__(self, classifier: Any = None, regressor: Any = None) -> None:
        self.classifier = classifier
        self.regressor = regressor

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.clf_ = clone(self.classifier).fit(X, (y == 0).astype(int))
        positive = y > 0
        if positive.any():
            self.reg_ = clone(self.regressor).fit(X[positive], y[positive])
        else:
            self.reg_ = None
        return self

    def predict(self, X):
        is_zero = self.clf_.predict(X) == 1
        out = np.zeros(len(X), dtype=float)
        if self.reg_ is not None and not np.all(is_zero):
            out[~is_zero] = self.reg_.predict(X[~is_zero])
        return out


class ClipRegressor(BaseEstimator, RegressorMixin):
    """Wrap any regressor and clip its predictions to ``[low, high]``.

    RK: the yield target is bounded [0, 100] by physics; unconstrained
    models occasionally predict slightly outside this range, corrupting
    RMSE with impossible values.
    """

    def __init__(self, estimator: Any = None, low: float = 0.0, high: float = 100.0) -> None:
        self.estimator = estimator
        self.low = low
        self.high = high

    def fit(self, X, y):
        if self.estimator is None:
            raise ValueError("ClipRegressor requires an inner estimator.")
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.estimator_.predict(X), self.low, self.high)
