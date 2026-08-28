"""Prediction: load the best model and generate the submission file.

The persisted artifact is the *full pipeline*
(FeatureEngineer -> Preprocessor -> best regressor), so prediction is a
single ``pipeline.predict(test_df[feature_columns])`` call -- no manual
scaling or feature selection needed.
"""

from __future__ import annotations

import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import Config

logger = logging.getLogger("reactor")


class Predictor:
    """Loads a trained pipeline and produces ``submission.csv``."""

    def __init__(self, config: Config) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def load_model(self) -> Any:
        """Load the best pipeline, falling back to saved base pipelines.

        Returns
        -------
        A fitted scikit-learn Pipeline exposing ``predict(X) -> ndarray``.

        Raises
        ------
        FileNotFoundError
            If no trained model exists anywhere on disk.
        """
        path = self.config.best_model_path
        if path.exists():
            return joblib.load(path)

        fallback = self._fallback_pipeline()
        if fallback is not None:
            logger.warning(
                "BEST_MODEL_PATH missing (%s); using the best saved base "
                "model pipeline as a fallback.", path,
            )
            return fallback

        raise FileNotFoundError(
            f"No trained model found at {path} and no fallback pipeline "
            "exists in the models directory. Run 'python main.py --stage "
            "train' first."
        )

    def _fallback_pipeline(self) -> Any:
        """Return a saved base-model pipeline (best by CV RMSE), or None.

        Used only when ``best_model.joblib`` is missing, e.g. after a
        partial run. Every saved ``model_<name>.joblib`` artifact is a
        complete FeatureEngineer -> Preprocessor -> Regressor pipeline,
        so it can produce real predictions.
        """
        if self.config.cv_results_path.exists():
            try:
                ranking = pd.read_csv(self.config.cv_results_path)
                base = ranking[ranking["type"] == "base"]
                base = base.sort_values("mean_rmse")
                if not base.empty:
                    name = base.iloc[0]["model"]
                    candidate = self.config.models_dir / f"model_{name}.joblib"
                    if candidate.exists():
                        return joblib.load(candidate)
            except Exception as exc:  # corrupted ranking -> try next strategy
                logger.warning("Fallback selection from CV results failed: %s", exc)

        # Last resort: any saved base pipeline at all.
        saved = sorted(self.config.models_dir.glob("model_*.joblib"))
        if saved:
            return joblib.load(saved[0])
        return None

    # ------------------------------------------------------------------
    # Prediction + submission
    # ------------------------------------------------------------------
    def predict(self, test_df: pd.DataFrame) -> np.ndarray:
        """Return predicted yields for the test feature matrix."""
        missing = [c for c in self.config.feature_columns if c not in test_df.columns]
        if missing:
            raise ValueError(f"Test data missing columns: {missing}")
        pipeline = self.load_model()
        X_test = test_df[self.config.feature_columns]
        predictions = np.asarray(pipeline.predict(X_test))
        logger.info("Produced %d predictions (mean=%.3f, std=%.3f)",
                    len(predictions), predictions.mean(), predictions.std())
        return predictions

    def generate_submission(self, test_df: pd.DataFrame) -> str:
        """Predict and write ``outputs/submissions/submission.csv``.

        Returns the path of the written file.
        """
        predictions = self.predict(test_df)
        submission = pd.DataFrame({
            "id": np.arange(len(predictions)),
            "overall_yield": np.round(predictions, 6),
        })
        path = self.config.submission_path
        path.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(path, index=False)
        logger.info("Submission written -> %s (rows=%d)", path, len(submission))
        self._persist_engineered_test(test_df)
        return str(path)

    def _persist_engineered_test(self, test_df: pd.DataFrame) -> None:
        """Store the engineered test matrix for inspection/debugging."""
        pipeline = self.load_model()
        if hasattr(pipeline, "named_steps") and "features" in pipeline.named_steps:
            fe = pipeline.named_steps["features"]
            engineered = fe.transform(test_df[self.config.feature_columns])
            engineered.to_csv(self.config.processed_test_path, index=False)
            logger.info("Engineered test matrix -> %s", self.config.processed_test_path)
