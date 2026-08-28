"""Model evaluation: metrics, diagnostic plots and learning curves.

Produces everything the hackathon report needs:

* regression metrics      -- RMSE, MAE, R^2 (and RMSE stays the headline)
* residual scatter plot   -- residual vs predicted, zero reference line
* residual histogram      -- normality / bias check
* predictions vs actual   -- identity line, quality of fit
* learning curve          -- train/val RMSE vs training-set size

All figures are saved to ``outputs/figures/`` as PNG.
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import learning_curve  # noqa: E402

from src.config import Config  # noqa: E402

logger = logging.getLogger("reactor")


class Evaluator:
    """Runs offline evaluation of a fitted pipeline and saves figures."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.figure_dir = config.figures_dir
        self.figure_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    @staticmethod
    def compute_metrics(y_true, y_pred) -> dict[str, float]:
        """Return RMSE, MAE and R^2 for a set of predictions."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        return {
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    # ------------------------------------------------------------------
    # Full evaluation with plots
    # ------------------------------------------------------------------
    def evaluate(
        self, pipeline: Any, X, y, label: str = "model"
    ) -> tuple[dict[str, float], list[str]]:
        """Predict, compute metrics and write diagnostic plots.

        Parameters
        ----------
        pipeline : fitted Pipeline
            Any object exposing ``predict`` (a fitted pipeline).
        X : pd.DataFrame
            Features of the evaluation set.
        y : array-like
            Ground-truth targets.
        label : str
            Slug used in output figure file names.

        Returns
        -------
        (metrics, figure_paths)
        """
        y_true = np.asarray(y)
        y_pred = np.asarray(pipeline.predict(X))
        metrics = self.compute_metrics(y_true, y_pred)

        residuals = y_true - y_pred
        fig_paths = [
            self._plot_residuals(y_pred, residuals, label),
            self._plot_predicted_vs_actual(y_true, y_pred, label),
        ]

        logger.info(
            "[%s] RMSE=%.4f MAE=%.4f R2=%.4f (n=%d)",
            label, metrics["rmse"], metrics["mae"], metrics["r2"], len(y_true),
        )
        return metrics, fig_paths

    def _plot_residuals(
        self, y_pred: np.ndarray, residuals: np.ndarray, label: str
    ) -> str:
        """Residual scatter + histogram, saved as one figure."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        axes[0].scatter(y_pred, residuals, s=22, alpha=0.7, color="#4C72B0")
        axes[0].axhline(0.0, color="red", ls="--", lw=1)
        axes[0].set_xlabel("Predicted yield")
        axes[0].set_ylabel("Residual (true - predicted)")
        axes[0].set_title("Residuals vs predicted")

        axes[1].hist(residuals, bins=20, color="#55A868", edgecolor="white")
        axes[1].axvline(0.0, color="red", ls="--", lw=1)
        axes[1].set_xlabel("Residual")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Residual distribution")

        fig.suptitle(f"Residual diagnostics — {label}")
        fig.tight_layout()
        path = self.figure_dir / f"residuals_{label}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        logger.debug("Saved figure %s", path)
        return str(path)

    def _plot_predicted_vs_actual(
        self, y_true: np.ndarray, y_pred: np.ndarray, label: str
    ) -> str:
        """Predicted vs actual with the identity line."""
        fig, ax = plt.subplots(figsize=(6, 6))
        lims = [
            min(y_true.min(), y_pred.min()),
            max(y_true.max(), y_pred.max()),
        ]
        ax.scatter(y_true, y_pred, s=24, alpha=0.7, color="#C44E52")
        ax.plot(lims, lims, color="black", ls="--", lw=1, label="perfect fit")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Actual yield")
        ax.set_ylabel("Predicted yield")
        ax.set_title(f"Predicted vs actual — {label}")
        ax.legend()
        fig.tight_layout()
        path = self.figure_dir / f"pred_vs_actual_{label}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return str(path)

    # ------------------------------------------------------------------
    # Learning curve
    # ------------------------------------------------------------------
    def plot_learning_curve(
        self, pipeline: Any, X, y, label: str = "model"
    ) -> str:
        """Train/validation RMSE as a function of training-set size.

        A widening gap between the curves signals overfitting; two flat
        curves close together signal underfitting or data scarcity.
        """
        train_sizes = np.linspace(0.1, 1.0, 6)
        _, train_scores, val_scores = learning_curve(
            pipeline, X, y, cv=self.config.cv_n_splits,
            scoring="neg_root_mean_squared_error",
            train_sizes=train_sizes, n_jobs=1,
        )
        train_mean = -train_scores.mean(axis=1)
        val_mean = -val_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        val_std = val_scores.std(axis=1)
        sizes = train_sizes * len(X)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(sizes, train_mean, "o-", color="#4C72B0", label="train RMSE")
        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std,
                        alpha=0.2, color="#4C72B0")
        ax.plot(sizes, val_mean, "s-", color="#C44E52", label="validation RMSE")
        ax.fill_between(sizes, val_mean - val_std, val_mean + val_std,
                        alpha=0.2, color="#C44E52")
        ax.set_xlabel("Training examples")
        ax.set_ylabel("RMSE")
        ax.set_title(f"Learning curve — {label}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        path = self.figure_dir / f"learning_curve_{label}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        logger.debug("Saved learning curve %s", path)
        return str(path)
