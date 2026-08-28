"""Feature engineering: domain features, interactions, polynomials, selection.

Physical rationale (series reactor A -> B -> C)
-----------------------------------------------
* ``residence_time`` = length / flow_rate.  With a fixed tube cross-section,
  reactor length is proportional to volume and flow rate determines how
  long fluid spends inside.  Yield of the *intermediate* B is maximised at
  an intermediate residence time (enough conversion of A, not too much
  over-reaction to C) -- this non-monotonic relationship is the single most
  informative engineered quantity.
* ``space_velocity`` = flow_rate / length (inverse residence time).
* ``thermal_driving_force`` = jacket_temperature - inlet_temperature.  Drives
  heat transfer into/out of the tube; temperature governs both rate
  constants, but their ratio (selectivity B vs C) is what matters.
* ``feed_molar_rate`` = flow_rate * concentration  (moles of A fed per min).
* ``damkohler_proxy`` = length * concentration / flow_rate.  A lumped
  ``(residence time) x (reactant abundance)`` term approximating the
  conversion extent for a first-order reaction.

Pipeline position
-----------------
This transformer runs **before** the Preprocessor so all ratios are
computed from physically meaningful raw units, and the Preprocessor then
imputes + standardises the full feature matrix.
"""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, mutual_info_regression

logger = logging.getLogger("reactor")

_EPS = 1e-6


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Builds domain, interaction and polynomial features, then selects.

    Parameters
    ----------
    build_domain_features : bool
        Add physically motivated reactor features (default True).
    build_interaction_features : bool
        Add degree-2 interaction/polynomial terms (default True).
    polynomial_degree : int
        Degree used by ``PolynomialFeatures`` (default 2).
    interaction_only : bool
        Only interaction terms (x_i * x_j), no pure powers (default True).
    use_feature_selection : bool
        Keep the top-K features by mutual information (default True).
    max_features_selected : int
        Number of features kept by selection (default 25).
    correlation_threshold : float
        Pairs of engineered features with |Pearson r| above this are
        de-duplicated (only the later column of each pair is dropped).
        Set close to 1 so only exact/mechanical duplicates are removed
        (default 0.995).
    """

    def __init__(
        self,
        build_domain_features: bool = True,
        build_interaction_features: bool = True,
        polynomial_degree: int = 2,
        interaction_only: bool = True,
        use_feature_selection: bool = True,
        max_features_selected: int = 25,
        correlation_threshold: float = 0.995,
    ) -> None:
        self.build_domain_features = build_domain_features
        self.build_interaction_features = build_interaction_features
        self.polynomial_degree = polynomial_degree
        self.interaction_only = interaction_only
        self.use_feature_selection = use_feature_selection
        self.max_features_selected = max_features_selected
        self.correlation_threshold = correlation_threshold

        self.base_columns_: list[str] = []
        self.domain_columns_: list[str] = []
        self.selected_columns_: list[str] = []
        self.dropped_columns_: list[str] = []
        self.selector_: SelectKBest | None = None
        self.feature_names_: list[str] = []
        self.correlation_matrix_: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None) -> "FeatureEngineer":
        """Learn polynomial mappings, de-duplication and feature selection.

        Parameters
        ----------
        X : pd.DataFrame
            Raw-scale training features.
        y : array-like
            Training target, used by mutual-information selection.
        """
        self.base_columns_ = X.columns.tolist()
        engineered = self._build_features(X)
        # Decide the correlation drop-set ONCE on the fit data; the same set
        # is applied verbatim in transform(), so fold-size variations can
        # never make fit/transform inconsistent.
        self.dropped_columns_ = self._correlated_drops(engineered)
        engineered = engineered.drop(
            columns=self.dropped_columns_, errors="ignore"
        )
        if y is not None and self.use_feature_selection:
            n_keep = min(self.max_features_selected, engineered.shape[1])
            self.selector_ = SelectKBest(
                mutual_info_regression, k=n_keep
            )
            self.selector_.fit(engineered, y)
            self.selected_columns_ = np.asarray(
                engineered.columns
            )[self.selector_.get_support()].tolist()
        else:
            self.selected_columns_ = engineered.columns.tolist()

        self.feature_names_ = self.selected_columns_
        logger.debug(
            "FeatureEngineer fitted: %d base -> %d engineered -> %d selected",
            len(self.base_columns_),
            engineered.shape[1],
            len(self.selected_columns_),
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the engineered feature set to ``X``."""
        engineered = self._build_features(X)
        if self.dropped_columns_:
            engineered = engineered.drop(
                columns=[c for c in self.dropped_columns_ if c in engineered.columns]
            )
        if self.selector_ is not None:
            engineered = engineered.loc[:, self.selected_columns_]
        return engineered.astype(np.float64)

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit on ``X`` (and ``y``) then transform."""
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Names of the features produced by this transformer."""
        return list(self.feature_names_)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path) -> None:
        """Persist the fitted engineer with joblib."""
        joblib.dump(self, path)
        logger.info("Saved feature engineer -> %s", path)

    @staticmethod
    def load(path) -> "FeatureEngineer":
        """Load a fitted feature engineer from disk."""
        return joblib.load(path)

    # ------------------------------------------------------------------
    # Correlation analysis (also used by the EDA notebook)
    # ------------------------------------------------------------------
    def analyze_correlations(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> pd.DataFrame:
        """Return the Pearson correlation matrix of the engineered features.

        For EDA / debugging: reveals near-duplicate features (|r| ~ 1)
        that are candidates for removal and the strongest linear drivers
        of the target.
        """
        engineered = self._build_features(X)
        if y is not None:
            engineered = engineered.copy()
            engineered["overall_yield"] = np.asarray(y).astype(float)
        return engineered.corr(method="pearson")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _build_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return base + domain + interaction features at raw scale.

        No de-duplication happens here: the drop-set is decided once in
        ``fit`` and applied verbatim by ``transform``, so the feature
        matrix is fold-size invariant.
        """
        X = X.copy()
        frames = [X[self.base_columns_]]

        if self.build_domain_features:
            domain = self._domain_features(X)
            self.domain_columns_ = domain.columns.tolist()
            frames.append(domain)

        if self.build_interaction_features and len(self.base_columns_) >= 2:
            poly = self._polynomial_features(X[self.base_columns_])
            frames.append(poly)

        return pd.concat(frames, axis=1)

    def _domain_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create the physically motivated reactor features."""
        flow = X["flow_rate_L_min"].clip(lower=_EPS)
        conc = X["concentration_mol_L"]
        length = X["length_m"].clip(lower=_EPS)
        inlet = X["inlet_temperature_K"]
        jacket = X["jacket_temperature_K"]

        domain = pd.DataFrame(index=X.index)
        domain["residence_time"] = length / flow
        domain["space_velocity"] = flow / length
        domain["thermal_driving_force"] = jacket - inlet
        domain["feed_molar_rate"] = flow * conc
        domain["damkohler_proxy"] = (length * conc) / flow
        domain["temperature_gap_ratio"] = (jacket - inlet) / np.maximum(inlet, _EPS)
        domain["temperature_jacket_to_inlet_ratio"] = jacket / np.maximum(inlet, _EPS)
        domain["flow_to_concentration_ratio"] = flow / np.maximum(conc, _EPS)
        domain["length_temperature_gap"] = length * (jacket - inlet)
        domain["thermal_load_index"] = (jacket - inlet) * conc
        domain["log_residence_time"] = np.log(domain["residence_time"].clip(lower=_EPS))
        domain["log_space_velocity"] = np.log(
            domain["space_velocity"].clip(lower=_EPS)
        )
        # Arrhenius-style exponential temperature factors (relative to a
        # reference of 400 K so the exponential never overflows).
        domain["arrhenius_inlet"] = np.exp(-5000.0 / np.maximum(inlet, _EPS))
        domain["arrhenius_jacket"] = np.exp(-5000.0 / np.maximum(jacket, _EPS))
        return domain

    def _polynomial_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Degree-2 interaction/polynomial expansion of the base features."""
        from sklearn.preprocessing import PolynomialFeatures

        poly = PolynomialFeatures(
            degree=self.polynomial_degree,
            interaction_only=self.interaction_only,
            include_bias=False,
        )
        poly.fit(X)
        all_names = poly.get_feature_names_out(X.columns)
        # With interaction_only=True the degree-1 terms duplicate the base
        # columns already present in the frame, so keep pure interactions.
        base_set = set(X.columns)
        keep_idx = [i for i, n in enumerate(all_names) if n not in base_set]
        names = [all_names[i] for i in keep_idx]
        return pd.DataFrame(
            poly.transform(X).astype(np.float64)[:, keep_idx],
            columns=names, index=X.index,
        )

    def _correlated_drops(self, df: pd.DataFrame) -> list[str]:
        """Return the *later* column of every |r| >= threshold pair.

        Uses the upper triangle only, so exactly one member of each
        duplicate pair is removed, never both.
        """
        if df.shape[1] < 2:
            return []
        corr = df.corr(method="pearson").abs()
        self.correlation_matrix_ = corr
        upper = corr.where(
            np.triu(np.ones(corr.shape), k=1).astype(bool)
        )
        drops = []
        for col in upper.columns:
            values = upper[col].dropna()
            if not values.empty and values.max() > self.correlation_threshold:
                drops.append(col)
        if drops:
            logger.debug("Dropping highly correlated features: %s", drops)
        return drops
