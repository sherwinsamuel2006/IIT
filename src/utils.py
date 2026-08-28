"""Shared utilities: logging, reproducible seeding and data loading.

Everything here is side-effect-light so modules can import it freely
without creating circular imports.
"""

from __future__ import annotations

import logging
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import Config, RAW_FALLBACK_PATHS


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a root logger that prints to stdout once.

    Parameters
    ----------
    level : int
        Logging level, e.g. ``logging.INFO``.

    Returns
    -------
    logging.Logger
        The configured root logger.
    """
    logger = logging.getLogger("reactor")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def set_global_seed(seed: int) -> None:
    """Seed every randomness source used by the pipeline.

    Parameters
    ----------
    seed : int
        Random seed applied to Python, NumPy and scikit-learn.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import sklearn  # noqa: F401

        sklearn.utils.check_random_state(seed)
    except Exception:  # pragma: no cover - sklearn always available
        pass


def ensure_raw_data(config: Config) -> None:
    """Copy the hackathon CSVs into ``data/raw`` if they are missing.

    The original files live in the repository root with ``(1)`` suffixes;
    this helper makes ``data/raw`` the canonical location.
    """
    config.ensure_directories()
    for target, fallback in RAW_FALLBACK_PATHS.items():
        if not target.exists() and fallback.exists():
            shutil.copy(fallback, target)
            logging.getLogger("reactor").info(
                "Copied raw data %s -> %s", fallback.name, target
            )


def load_raw_dataframe(path: Path, config: Config) -> pd.DataFrame:
    """Load a raw CSV, standardising column names and numeric coercion.

    Parameters
    ----------
    path : Path
        Path to the CSV file.
    config : Config
        Project configuration (used for schema awareness).

    Returns
    -------
    pd.DataFrame
        DataFrame with trimmed column names and coerced numeric dtypes.
    """
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    required = set(config.feature_columns)
    present = set(df.columns)
    if not required.issubset(present):
        missing = required - present
        raise ValueError(f"Missing expected columns in {path.name}: {sorted(missing)}")
    return df


def persist_processed(df: pd.DataFrame, path: Path, label: str) -> None:
    """Write a processed DataFrame to CSV, logging the shape.

    Parameters
    ----------
    df : pd.DataFrame
        Data to persist.
    path : Path
        Destination path.
    label : str
        Human-readable label used in the log message.
    """
    df.to_csv(path, index=False)
    logging.getLogger("reactor").info(
        "Saved %s: %s (rows=%d, cols=%d)", label, path, *df.shape
    )


def root_mean_squared_error(y_true, y_pred) -> float:
    """Compute RMSE between true and predicted values."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def safe_json_round(value: Optional[float], digits: int = 6) -> Optional[float]:
    """Round a float for JSON output, tolerating non-finite values."""
    if value is None:
        return None
    if not np.isfinite(value):
        return None
    return round(float(value), digits)
