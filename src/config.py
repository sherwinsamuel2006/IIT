"""Central configuration for the ML Reactor Predictor project.

Every hard-coded value that affects the pipeline (random seed, file
locations, cross-validation parameters, feature engineering knobs and
Optuna tuning settings) lives here so the rest of the code stays
parameter-driven and reproducible.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project root (two levels up from this file: src/config.py -> project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Data locations
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_TRAIN_PATH = RAW_DATA_DIR / "train_dataset.csv"
RAW_TEST_PATH = RAW_DATA_DIR / "test_dataset.csv"

PROCESSED_TRAIN_PATH = PROCESSED_DATA_DIR / "train_processed.csv"
PROCESSED_TEST_PATH = PROCESSED_DATA_DIR / "test_processed.csv"

# ---------------------------------------------------------------------------
# Model & output locations
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
SUBMISSIONS_DIR = OUTPUTS_DIR / "submissions"
CATBOOST_INFO_DIR = OUTPUTS_DIR / "catboost_info"

# Saved artifacts
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
SELECTOR_PATH = MODELS_DIR / "feature_selector.joblib"
CV_RESULTS_PATH = OUTPUTS_DIR / "cv_results.csv"
TUNING_RESULTS_PATH = OUTPUTS_DIR / "tuning_results.csv"
FINAL_METRICS_PATH = OUTPUTS_DIR / "final_metrics.json"
SUBMISSION_PATH = SUBMISSIONS_DIR / "submission.csv"
RAW_FALLBACK_PATHS = {
    RAW_TRAIN_PATH: PROJECT_ROOT / "train_dataset (1).csv",
    RAW_TEST_PATH: PROJECT_ROOT / "test_dataset (1).csv",
}

# ---------------------------------------------------------------------------
# Randomness (reproducibility)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42


class Config:
    """Immutable-style configuration bundle passed through the pipeline."""

    def __init__(self) -> None:
        # --- Randomness (reproducibility) ---------------------------------
        self.random_seed: int = RANDOM_SEED

        # --- Paths ---------------------------------------------------------
        self.raw_train_path: Path = RAW_TRAIN_PATH
        self.raw_test_path: Path = RAW_TEST_PATH
        self.processed_train_path: Path = PROCESSED_TRAIN_PATH
        self.processed_test_path: Path = PROCESSED_TEST_PATH
        self.models_dir: Path = MODELS_DIR
        self.outputs_dir: Path = OUTPUTS_DIR
        self.figures_dir: Path = FIGURES_DIR
        self.submissions_dir: Path = SUBMISSIONS_DIR
        self.best_model_path: Path = BEST_MODEL_PATH
        self.scaler_path: Path = SCALER_PATH
        self.selector_path: Path = SELECTOR_PATH
        self.cv_results_path: Path = CV_RESULTS_PATH
        self.tuning_results_path: Path = TUNING_RESULTS_PATH
        self.final_metrics_path: Path = FINAL_METRICS_PATH
        self.submission_path: Path = SUBMISSION_PATH
        self.catboost_info_dir: Path = CATBOOST_INFO_DIR

        # --- Data schema ---------------------------------------------------
        self.feature_columns: list[str] = [
            "flow_rate_L_min",
            "concentration_mol_L",
            "inlet_temperature_K",
            "length_m",
            "jacket_temperature_K",
        ]
        self.target_column: str = "overall_yield"
        self.id_column: str | None = None  # no explicit ID in the data

        # --- Cross-validation ----------------------------------------------
        self.cv_n_splits: int = 5
        self.cv_n_repeats: int = 5        # repeated CV -> more stable estimate
        self.cv_shuffle: bool = True

        # --- Preprocessing -------------------------------------------------
        self.scaling: bool = True         # StandardScaler for linear/kernel models
        self.drop_duplicates: bool = False  # handled once at dataset level

        # --- Feature engineering -------------------------------------------
        self.build_domain_features: bool = True
        self.build_interaction_features: bool = True
        self.polynomial_degree: int = 2
        self.interaction_only: bool = True   # avoid pure squares if True
        self.use_feature_selection: bool = True
        self.max_features_selected: int = 18

        # --- Optuna tuning -------------------------------------------------
        self.tune_enabled: bool = True
        self.n_trials_per_model: int = 100
        self.tuning_timeout_seconds: int | None = 1200
        self.tuning_cv_folds: int = 5
        self.tuning_cv_repeats: int = 1   # stratified folds; repeat kept low for speed

        # --- Training ------------------------------------------------------
        self.test_size_holdout: float = 0.2  # for learning curves / final eval

    def ensure_directories(self) -> None:
        """Create every directory the pipeline needs (idempotent)."""
        for path in (
            RAW_DATA_DIR,
            PROCESSED_DATA_DIR,
            MODELS_DIR,
            FIGURES_DIR,
            SUBMISSIONS_DIR,
            CATBOOST_INFO_DIR,
        ):
            path.mkdir(parents=True, exist_ok=True)


config = Config()
