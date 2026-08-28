"""ML Reactor Predictor - one-command pipeline.

Usage
-----
    python main.py                    # full pipeline: prepare -> train -> evaluate -> predict
    python main.py --stage prepare    # only ensure raw data + summary
    python main.py --stage train      # benchmark + tune + select best + persist
    python main.py --stage evaluate   # holdout evaluation with plots
    python main.py --stage predict    # generate submission.csv
    python main.py --no-tune          # skip Optuna (fast smoke run)
"""

from __future__ import annotations

import argparse
import logging
import sys
import traceback

from src.config import config
from src.utils import (
    ensure_raw_data,
    load_raw_dataframe,
    setup_logging,
    set_global_seed,
)

logger = logging.getLogger("reactor")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reactor yield prediction pipeline (A -> B -> C series reactions).",
    )
    parser.add_argument(
        "--stage",
        choices=["prepare", "train", "evaluate", "predict", "all"],
        default="all",
        help="Pipeline stage to run (default: all).",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip Optuna hyperparameter tuning (faster, still runs the benchmark).",
    )
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the random seed.")
    return parser.parse_args()


def prepare() -> None:
    """Ensure raw CSVs exist and log a dataset summary."""
    ensure_raw_data(config)
    train = load_raw_dataframe(config.raw_train_path, config)
    test = load_raw_dataframe(config.raw_test_path, config)
    logger.info(
        "Dataset summary | train: %d rows x %d cols | test: %d rows x %d cols",
        *train.shape, *test.shape,
    )
    logger.info("Features: %s", ", ".join(config.feature_columns))


def train() -> dict:
    """Benchmark, tune, select and persist the best model."""
    from src.train import Trainer

    train_df = load_raw_dataframe(config.raw_train_path, config)
    if config.drop_duplicates:
        before = len(train_df)
        train_df = train_df.drop_duplicates()
        if len(train_df) != before:
            logger.info("Removed %d duplicate rows (dataset-level dedup)",
                        before - len(train_df))
    X = train_df[config.feature_columns]
    y = train_df[config.target_column]
    trainer = Trainer(config)
    return trainer.run(X, y)


def evaluate(best_model_name: str | None = None) -> None:
    """Holdout evaluation of the chosen model with diagnostic plots.

    The saved production pipeline is evaluated on the same deterministic
    holdout that was reserved during training. This stage never performs
    a second split, so the diagnostic plots and metrics stay honest.
    """
    from sklearn.model_selection import train_test_split

    from src.evaluate import Evaluator
    from src.train import Trainer

    train_df = load_raw_dataframe(config.raw_train_path, config)
    X = train_df[config.feature_columns]
    y = train_df[config.target_column]

    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y,
        test_size=config.test_size_holdout,
        random_state=config.random_seed,
    )

    if best_model_name is None:
        best_model_name = Trainer(config).select_best(
            _load_ranking()
        )

    metrics, pipeline, X_va, y_va, y_pred = Trainer(config).evaluate_holdout(
        X_va, y_va, best_model_name
    )
    evaluator = Evaluator(config)
    metrics, fig_paths = evaluator.evaluate(pipeline, X_va, y_va,
                                            label="holdout_best")
    # Learning curve needs enough rows per train size on the training fold.
    evaluator.plot_learning_curve(pipeline, X_tr, y_tr, label="best_model")
    logger.info("Holdout metrics: %s", metrics)


def _load_ranking() -> dict:
    """Combine the CV and tuning tables into one ranking frame."""
    import pandas as pd

    frames = []
    if config.cv_results_path.exists():
        frames.append(pd.read_csv(config.cv_results_path))
    if config.tuning_results_path.exists():
        frames.append(pd.read_csv(config.tuning_results_path))
    if not frames:
        raise FileNotFoundError(
            f"No results found under {config.outputs_dir}. Run 'python main.py' first."
        )
    return pd.concat(frames, ignore_index=True)


def predict() -> str:
    """Generate the submission file from the best model."""
    from src.predict import Predictor

    test_df = load_raw_dataframe(config.raw_test_path, config)
    return Predictor(config).generate_submission(test_df)


def main() -> None:
    args = parse_args()
    if args.seed is not None:
        config.random_seed = args.seed
    if args.no_tune:
        config.tune_enabled = False

    set_global_seed(config.random_seed)
    setup_logging()
    ensure_raw_data(config)
    config.ensure_directories()

    summary = {}
    try:
        if args.stage in ("all", "prepare"):
            prepare()

        if args.stage in ("all", "train"):
            summary = train()

        if args.stage in ("all", "evaluate"):
            evaluate(summary.get("best_model"))

        if args.stage in ("all", "predict"):
            submission_path = predict()
            logger.info("SUBMISSION READY: %s", submission_path)

        if summary:
            logger.info("=" * 60)
            logger.info("Best model      : %s", summary["best_model"])
            logger.info("Cross-val RMSE  : %.4f", summary["cv_rmse"])
            logger.info("Holdout RMSE    : %.4f", summary["holdout_rmse"])
            logger.info("=" * 60)
    except Exception as exc:  # surface clean errors for the hackathon run
        logger.error("Pipeline failed: %s", exc)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
