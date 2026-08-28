"""Preprocessing: cleaning, imputation, encoding and scaling.

Design notes
------------
* ``Preprocessor`` is an scikit-learn compatible transformer
  (``BaseEstimator``/``TransformerMixin``) so it can be embedded inside
  a ``Pipeline`` together with the model.  This guarantees that the
  imputer / encoder / scaler are *fitted on training folds only* and
  never leak validation or test information.
* Missing values are imputed with the median for numeric columns (robust
  to outliers) and the most frequent value for categorical columns.
* Numeric coercion is applied with ``errors="coerce"`` so malformed
  values become NaN and are imputed afterwards.
* Duplicate rows are dropped (this is a *global* cleanup, not a learned
  transformation, hence it happens in ``fit`` and is idempotent).
"""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger("reactor")


class Preprocessor(BaseEstimator, TransformerMixin):
    """Cleans raw data and produces a ready-to-model numeric matrix.

    Parameters
    ----------
    scaling : bool
        Whether to standardise numeric features (recommended for
        linear / kernel / distance based models).
    drop_duplicates : bool
        If True, duplicated rows are removed from the incoming frame.
        Use with care: it changes the row count, so duplicates are best
        removed ONCE at the dataset level before any train/test split.
    """

    def __init__(self, scaling: bool = True, drop_duplicates: bool = False) -> None:
        self.scaling = scaling
        self.drop_duplicates = drop_duplicates
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.numeric_imputer_: SimpleImputer | None = None
        self.categorical_imputer_: SimpleImputer | None = None
        self.encoder_: OneHotEncoder | None = None
        self.scaler_: StandardScaler | None = None
        self.encoded_columns_: list[str] = []
        self.numeric_clip_bounds_: dict[str, tuple[float, float]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> "Preprocessor":
        """Learn imputation values, encoder categories and scaler stats.

        Parameters
        ----------
        X : pd.DataFrame
            Raw training features.
        y : optional
            Ignored, kept for sklearn pipeline compatibility.
        """
        X = self._coerce_dtypes(X)
        if self.drop_duplicates:
            X = X.drop_duplicates()

        self.numeric_cols_ = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols_ = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if self.numeric_cols_:
            self.numeric_imputer_ = SimpleImputer(strategy="median")
            self.numeric_imputer_.fit(X[self.numeric_cols_])
            for col in self.numeric_cols_:
                q_low = X[col].quantile(0.01)
                q_high = X[col].quantile(0.99)
                lo = float(q_low)
                hi = float(q_high)
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    self.numeric_clip_bounds_[col] = (lo, hi)

        if self.categorical_cols_:
            self.categorical_imputer_ = SimpleImputer(strategy="most_frequent")
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            filled = self.categorical_imputer_.fit_transform(X[self.categorical_cols_])
            self.encoder_.fit(filled)

        if self.scaling and self.numeric_cols_:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(
                self.numeric_imputer_.transform(X[self.numeric_cols_])
            )
        logger.debug(
            "Preprocessor fitted: %d numeric cols, %d categorical cols",
            len(self.numeric_cols_),
            len(self.categorical_cols_),
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clean, impute, encode and scale ``X`` using learned state."""
        if not self.numeric_cols_ and not self.categorical_cols_:
            raise ValueError("Preprocessor must be fitted before transform().")

        X = self._coerce_dtypes(X)
        if self.drop_duplicates:
            X = X.drop_duplicates()

        parts: list[pd.DataFrame] = []
        if self.numeric_cols_:
            missing = [c for c in self.numeric_cols_ if c not in X.columns]
            if missing:
                raise ValueError(f"Missing numeric columns: {missing}")
            numeric = pd.DataFrame(
                self.numeric_imputer_.transform(X[self.numeric_cols_]),
                columns=self.numeric_cols_,
                index=X.index,
            )
            if self.numeric_clip_bounds_:
                for col, (lo, hi) in self.numeric_clip_bounds_.items():
                    if col in numeric.columns:
                        numeric[col] = numeric[col].clip(lower=lo, upper=hi)
            parts.append(numeric)

        if self.categorical_cols_:
            missing = [c for c in self.categorical_cols_ if c not in X.columns]
            if missing:
                raise ValueError(f"Missing categorical columns: {missing}")
            filled = self.categorical_imputer_.transform(X[self.categorical_cols_])
            encoded = self.encoder_.transform(filled)
            self.encoded_columns_ = [
                f"{col}_{cat}"
                for col, cats in zip(
                    self.categorical_cols_, self.encoder_.categories_
                )
                for cat in cats
            ]
            encoded_df = pd.DataFrame(
                encoded, columns=self.encoded_columns_, index=X.index
            )
            parts.append(encoded_df)

        result = pd.concat(parts, axis=1)

        if self.scaling and self.numeric_cols_:
            scaled = self.scaler_.transform(result[self.numeric_cols_].to_numpy())
            result[self.numeric_cols_] = scaled

        return result.astype(np.float64)

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit on ``X`` then return the transformed matrix."""
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    def save(self, path) -> None:
        """Persist the fitted preprocessor with joblib."""
        joblib.dump(self, path)
        logger.info("Saved preprocessor -> %s", path)

    @staticmethod
    def load(path) -> "Preprocessor":
        """Load a fitted preprocessor from disk."""
        return joblib.load(path)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    @staticmethod
    def _coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
        """Force numeric columns to float; malformed cells become NaN."""
        out = df.copy()
        for col in out.columns:
            if out[col].dtype == "object":
                coerced = pd.to_numeric(out[col], errors="coerce")
                if not coerced.isna().all():
                    out[col] = coerced
            if np.issubdtype(out[col].dtype, np.number):
                out[col] = out[col].astype(np.float64)
        return out
