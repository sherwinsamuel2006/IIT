"""Training: model benchmarking, Optuna tuning, best-model selection.

Pipeline layout (shared by every model)::

    FeatureEngineer -> Preprocessor -> Regressor

Both transformers are scikit-learn compatible, so ``Pipeline.fit``
clones and refits them inside **every cross-validation fold** -- feature
selection and scaling can therefore never leak information from the
validation folds.

Workflow
--------
1. ``benchmark``  : repeated K-fold RMSE for 10 candidate regressors.
2. ``tune``       : Optuna optimisation of RandomForest / XGBoost /
                    LightGBM / CatBoost (RMSE minimised via CV).
3. ``select_best``: ranks base + tuned candidates, picks the winner.
4. ``fit_production``: retrains the winner on 100% of the data and
                    persists every artifact.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from optuna.samplers import TPESampler
from optuna.trial import Trial
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.config import Config
from src.feature_engineering import FeatureEngineer
from src.models import ClipRegressor, ZeroHurdle
from src.preprocessing import Preprocessor
from src.utils import persist_processed, root_mean_squared_error, set_global_seed

logger = logging.getLogger("reactor")

NEG_RMSE = "neg_root_mean_squared_error"


class RepeatedStratifiedKFold:
    """Repeated stratified K-fold splitter.

    sklearn ships ``RepeatedKFold`` and ``StratifiedKFold`` but not a
    repeated *stratified* variant. The target is heavily zero-inflated
    (~25% of rows are exactly zero yield), so plain repeated K-fold
    produces folds with very different zero-fractions and the CV RMSE
    estimate bounces from fold to fold. This splitter stratifies on the
    binary ``(y == 0)`` label and repeats the whole scheme with different
    shuffle seeds, stabilising the estimate and the model selection.
    """

    def __init__(self, n_splits: int = 5, n_repeats: int = 5,
                 random_state: int | None = 42) -> None:
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.random_state = random_state

    def split(self, X, y, groups=None):
        y = np.asarray(y).ravel()
        bin_label = (y == 0).astype(int)
        base_seed = 0 if self.random_state is None else int(self.random_state)
        for repeat in range(self.n_repeats):
            skf = StratifiedKFold(
                n_splits=self.n_splits,
                shuffle=True,
                random_state=base_seed + repeat,
            )
            for train_idx, test_idx in skf.split(X, bin_label):
                yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits * self.n_repeats


class ModelFactory:
    """Builds default, small-data-appropriate regressors for benchmarking."""

    def __init__(self, seed: int, train_dir: str | None = None) -> None:
        self.seed = seed
        self.train_dir = train_dir

    def base_models(self) -> dict[str, Any]:
        """Return {name: estimator} for the 10 benchmark regressors."""
        return {
            "LinearRegression": LinearRegression(),
            "DecisionTree": DecisionTreeRegressor(
                max_depth=8, min_samples_leaf=3, random_state=self.seed
            ),
            "RandomForest": RandomForestRegressor(
                n_estimators=400, max_depth=10, min_samples_leaf=2,
                random_state=self.seed, n_jobs=-1,
            ),
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=250, learning_rate=0.05, max_depth=3,
                subsample=0.9, random_state=self.seed,
            ),
            "ExtraTrees": ExtraTreesRegressor(
                n_estimators=400, max_depth=None, min_samples_leaf=2,
                random_state=self.seed, n_jobs=-1,
            ),
            "XGBoost": XGBRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                tree_method="hist", random_state=self.seed, n_jobs=-1,
                verbosity=0,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=300, learning_rate=0.05, num_leaves=16,
                max_depth=6, subsample=0.9, colsample_bytree=0.9,
                random_state=self.seed, n_jobs=-1, verbose=-1,
            ),
            "CatBoost": CatBoostRegressor(
                iterations=300, learning_rate=0.05, depth=6,
                l2_leaf_reg=3.0, random_seed=self.seed, verbose=0,
                train_dir=self.train_dir,
            ),
            "SVR": SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.1),
            "KNN": KNeighborsRegressor(n_neighbors=5, weights="distance"),
        }

    def tuned_models(self) -> dict[str, Callable[[dict], Any]]:
        """Return {name: params -> estimator} for the 4 tunable models."""
        return {
            "RandomForest": lambda p: RandomForestRegressor(
                n_estimators=int(p["n_estimators"]),
                max_depth=int(p["max_depth"]),
                min_samples_split=int(p["min_samples_split"]),
                min_samples_leaf=int(p["min_samples_leaf"]),
                max_features=p["max_features"],
                random_state=self.seed, n_jobs=-1,
            ),
            "XGBoost": lambda p: XGBRegressor(
                n_estimators=int(p["n_estimators"]),
                learning_rate=p["learning_rate"],
                max_depth=int(p["max_depth"]),
                min_child_weight=p["min_child_weight"],
                subsample=p["subsample"],
                colsample_bytree=p["colsample_bytree"],
                colsample_bylevel=p.get("colsample_bylevel", 1.0),
                gamma=p.get("gamma", 0.0),
                reg_lambda=p["reg_lambda"],
                reg_alpha=p["reg_alpha"],
                tree_method="hist", random_state=self.seed, n_jobs=-1,
                verbosity=0,
            ),
            "LightGBM": lambda p: LGBMRegressor(
                n_estimators=int(p["n_estimators"]),
                learning_rate=p["learning_rate"],
                num_leaves=int(p["num_leaves"]),
                max_depth=int(p["max_depth"]),
                min_child_samples=int(p["min_child_samples"]),
                subsample=p["subsample"],
                colsample_bytree=p["colsample_bytree"],
                reg_lambda=p["reg_lambda"],
                random_state=self.seed, n_jobs=-1, verbose=-1,
            ),
            "CatBoost": lambda p: CatBoostRegressor(
                iterations=int(p["iterations"]),
                learning_rate=p["learning_rate"],
                depth=int(p["depth"]),
                l2_leaf_reg=p["l2_leaf_reg"],
                bagging_temperature=p["bagging_temperature"],
                random_seed=self.seed, verbose=0,
                train_dir=self.train_dir,
            ),
            "ZeroHurdle": lambda p: ZeroHurdle(
                classifier=ExtraTreesClassifier(
                    n_estimators=int(p["n_estimators"]),
                    min_samples_leaf=int(p["min_samples_leaf"]),
                    max_features=p["max_features"],
                    random_state=self.seed, n_jobs=-1,
                ),
                regressor=ExtraTreesRegressor(
                    n_estimators=int(p["n_estimators"]),
                    min_samples_leaf=int(p["min_samples_leaf"]),
                    max_features=p["max_features"],
                    random_state=self.seed, n_jobs=-1,
                ),
            ),
        }

    def stack_builder(self) -> Callable[[dict[str, Any]], StackingRegressor]:
        """Return a builder that stacks all tuned GBDT-family members.

        The stacking meta-learner (elastic-net style ridge) learns how to
        weight the four tuned boosters/trees, which usually beats any
        single one on small tabular data.
        """
        def build(params: dict[str, Any]) -> StackingRegressor:
            estimators = []
            for base, base_params in params.items():
                if base == "ZeroHurdle":
                    logger.warning(
                        "Skipping %s inside stack_builder(); it is a two-part regressor "
                        "and is not accepted by StackingRegressor's regressor validation.",
                        base,
                    )
                    continue
                if base in self.tuned_models():
                    estimators.append((base.lower(), self.tuned_models()[base](base_params)))
            if not estimators:
                raise ValueError(
                    "No stackable tuned regressor families remain after filtering."
                )
            return StackingRegressor(
                estimators=estimators,
                final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]),
                cv=5,
                n_jobs=1,
            )
        return build


class Trainer:
    """Orchestrates benchmarking, tuning and best-model persistence."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.factory = ModelFactory(
            config.random_seed,
            train_dir=str(config.catboost_info_dir),
        )
        self.feature_columns = config.feature_columns
        self.target_column = config.target_column

    # ------------------------------------------------------------------
    # Pipeline construction
    # ------------------------------------------------------------------
    def make_pipeline(self, model: Any) -> Pipeline:
        """Build the canonical FeatureEngineer -> Preprocessor -> model pipeline."""
        fe = FeatureEngineer(
            build_domain_features=self.config.build_domain_features,
            build_interaction_features=self.config.build_interaction_features,
            polynomial_degree=self.config.polynomial_degree,
            interaction_only=self.config.interaction_only,
            use_feature_selection=self.config.use_feature_selection,
            max_features_selected=self.config.max_features_selected,
        )
        prep = Preprocessor(
            scaling=self.config.scaling,
            drop_duplicates=self.config.drop_duplicates,
        )
        clipped_model = ClipRegressor(model, low=0.0, high=100.0)
        return Pipeline([("features", fe), ("prep", prep), ("model", clipped_model)])

    def _cv_scores(self, X: pd.DataFrame, y: pd.Series, model: Any) -> np.ndarray:
        """Repeated stratified K-fold RMSE scores for a model inside a pipeline."""
        cv = RepeatedStratifiedKFold(
            n_splits=self.config.cv_n_splits,
            n_repeats=self.config.cv_n_repeats,
            random_state=self.config.random_seed,
        )
        scores = cross_val_score(
            self.make_pipeline(model), X, y, cv=cv, scoring=NEG_RMSE, n_jobs=1
        )
        if np.isnan(scores).any():
            raise RuntimeError(
                "cross_val_score produced NaN scores; a CV fold failed. "
                "Run with error_score='raise' to debug."
            )
        rmses = -scores
        logger.info(
            "Per-fold RMSE | min=%.3f max=%.3f range=%.3f (n=%d folds)",
            rmses.min(), rmses.max(), rmses.max() - rmses.min(), len(rmses),
        )
        return rmses

    # ------------------------------------------------------------------
    # Step 7: benchmark all base models
    # ------------------------------------------------------------------
    def benchmark(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Run repeated-CV RMSE for every base model.

        Returns
        -------
        pd.DataFrame
            Per-model mean/std RMSE sorted ascending (best first).
        """
        logger.info("Benchmarking %d base models with repeated %d-fold CV...",
                    len(self.factory.base_models()), self.config.cv_n_splits)
        rows = []
        for name, model in self.factory.base_models().items():
            scores = self._cv_scores(X, y, model)
            rows.append({
                "model": name,
                "mean_rmse": round(float(scores.mean()), 4),
                "std_rmse": round(float(scores.std()), 4),
                "type": "base",
            })
            logger.info("  %-18s RMSE = %.4f +/- %.4f", name, scores.mean(), scores.std())
        return pd.DataFrame(rows).sort_values("mean_rmse").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 8: Optuna tuning
    # ------------------------------------------------------------------
    def tune(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Optimise RandomForest / XGBoost / LightGBM / CatBoost with Optuna."""
        if not self.config.tune_enabled:
            logger.info("Tuning disabled by config.")
            return pd.DataFrame()

        cv = RepeatedStratifiedKFold(
            n_splits=self.config.tuning_cv_folds,
            n_repeats=self.config.tuning_cv_repeats,
            random_state=self.config.random_seed,
        )
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        tuned_rows = []
        best_params: dict[str, dict] = {}

        for name, builder in self.factory.tuned_models().items():
            objective = self._make_objective(builder, X, y, cv)
            sampler = TPESampler(seed=self.config.random_seed)
            study = optuna.create_study(
                direction="minimize", sampler=sampler,
                study_name=f"tune_{name}",
            )
            try:
                study.optimize(
                    objective,
                    n_trials=self.config.n_trials_per_model,
                    timeout=self.config.tuning_timeout_seconds,
                    show_progress_bar=False,
                )
            except KeyboardInterrupt:
                logger.warning("Tuning of %s interrupted; keeping best so far.", name)

            if not study.trials:
                logger.warning(
                    "Tuning of %s produced no completed trials; skipping.", name
                )
                continue
            best = study.best_trial
            best_params[name] = dict(best.params)
            logger.info(
                "  Tuned %-14s RMSE = %.4f (params=%s)",
                name, best.value, {k: round(v, 4) if isinstance(v, float) else v
                                   for k, v in best.params.items()},
            )
            tuned_rows.append({
                "model": f"{name}_tuned",
                "mean_rmse": round(float(best.value), 4),
                "std_rmse": 0.0,
                "type": "tuned",
                "params": json.dumps(best.params),
            })

        # Stack the tuned regressor family -- the hurdle model is not a
        # standalone estimator the stacking regressor can see inside the
        # final meta-learner. Build the stack only from strictly valid
        # regressors so the ensemble CV evidence stays comparable.
        stackable_params = {
            name: params for name, params in best_params.items()
            if name != "ZeroHurdle"
        }
        if len(stackable_params) > 1:
            stack = self.factory.stack_builder()(stackable_params)
            stack_scores = cross_val_score(
                self.make_pipeline(stack), X, y, cv=cv, scoring=NEG_RMSE
            )
            logger.info(
                "  Stack(GBM family)  RMSE = %.4f",
                -stack_scores.mean(),
            )
            tuned_rows.append({
                "model": "Stack_tuned",
                "mean_rmse": round(float(-stack_scores.mean()), 4),
                "std_rmse": 0.0,
                "type": "tuned",
                "params": json.dumps(stackable_params),
            })

        return pd.DataFrame(tuned_rows)

    def _make_objective(
        self, builder: Callable[[dict], Any], X: pd.DataFrame, y: pd.Series, cv
    ) -> Callable[[Trial], float]:
        """Wrap Optuna trials around CV-RMSE of the full pipeline."""
        def objective(trial: Trial) -> float:
            params = self._suggest_params(trial, builder)
            model = builder(params)
            pipeline = self.make_pipeline(model)
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring=NEG_RMSE)
            return float(-scores.mean())
        return objective

    @staticmethod
    def _suggest_params(trial: Trial, builder) -> dict:
        """Ask Optuna for hyperparameters matching the model family."""
        import inspect
        src = inspect.getsource(builder)
        if "RandomForestRegressor" in src:
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 16),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
                "max_features": trial.suggest_categorical(
                    "max_features", [0.3, 0.5, 0.7, 0.9, 1.0]),
            }
        if "XGBRegressor" in src:
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.6, 1.0),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            }
        if "LGBMRegressor" in src:
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 4, 48),
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "min_child_samples": trial.suggest_int("min_child_samples", 2, 20),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
        if "CatBoostRegressor" in src:
            return {
                "iterations": trial.suggest_int("iterations", 100, 600, step=50),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "depth": trial.suggest_int("depth", 4, 10),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            }
        if "ZeroHurdle" in src:
            return {
                "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 4),
                "max_features": trial.suggest_float("max_features", 0.5, 1.0),
            }
        raise ValueError("Unknown model family for tuning.")

    # ------------------------------------------------------------------
    # Selection + persistence
    # ------------------------------------------------------------------
    def select_best(self, combined: pd.DataFrame) -> str:
        """Return the model with the lowest pessimistic CV RMSE.

        Ranks on ``mean_rmse + 0.5 * std_rmse`` instead of the raw mean so
        a model that wins only because of one lucky fold loses to a
        consistently-good one. Tuned rows carry std_rmse = 0 (Optuna
        reports only the mean), so their pessimistic score equals the mean.
        """
        ranked = combined.copy()
        ranked["std_rmse"] = ranked["std_rmse"].fillna(0.0)
        ranked["pessimistic_rmse"] = ranked["mean_rmse"] + 0.5 * ranked["std_rmse"]
        best = ranked.sort_values("pessimistic_rmse").iloc[0]
        logger.info(
            "Best model (pessimistic): %s (mean=%.4f + 0.5*std=%.4f = %.4f)",
            best["model"], best["mean_rmse"], best["std_rmse"],
            best["pessimistic_rmse"],
        )
        return str(best["model"])

    def get_estimator(self, name: str) -> Any:
        """Resolve a model name to an estimator (base or tuned params)."""
        if name == "Stack_tuned":
            path = self.config.tuning_results_path
            if not path.exists():
                raise FileNotFoundError(
                    f"Tuning results missing at {path}; cannot rebuild '{name}'. "
                    "Run tuning first or clear outputs/ and retrain."
                )
            results = pd.read_csv(path)
            row = results[results["model"] == name].iloc[0]
            params = json.loads(row["params"])
            return self.factory.stack_builder()(params)
        if name.endswith("_tuned"):
            base = name[: -len("_tuned")]
            path = self.config.tuning_results_path
            if not path.exists():
                raise FileNotFoundError(
                    f"Tuning results missing at {path}; cannot rebuild '{name}'. "
                    "Run tuning first or clear outputs/ and retrain."
                )
            results = pd.read_csv(path)
            row = results[results["model"] == name].iloc[0]
            params = json.loads(row["params"])
            return self.factory.tuned_models()[base](params)
        return self.factory.base_models()[name]

    def fit_and_save_all(self, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        """Refit and persist every base model pipeline on the full dataset."""
        artifacts = {}
        for name, model in self.factory.base_models().items():
            pipeline = self.make_pipeline(model)
            pipeline.fit(X, y)
            path = self.config.models_dir / f"model_{name}.joblib"
            joblib.dump(pipeline, path)
            artifacts[name] = path
        logger.info("Saved %d base model pipelines to %s",
                    len(artifacts), self.config.models_dir)
        return artifacts

    def fit_production(self, X: pd.DataFrame, y: pd.Series, best_name: str) -> Pipeline:
        """Retrain the winner on 100% of the data and save it.

        Returns the fitted pipeline so callers can also evaluate it.
        """
        estimator = self.get_estimator(best_name)
        pipeline = self.make_pipeline(estimator)
        pipeline.fit(X, y)
        joblib.dump(pipeline, self.config.best_model_path)
        # Persist the fitted transformers separately for inspection.
        pipeline.named_steps["features"].save(self.config.selector_path)
        pipeline.named_steps["prep"].save(self.config.scaler_path)
        logger.info("Production model '%s' fitted on %d rows -> %s",
                    best_name, len(X), self.config.best_model_path)
        return pipeline

    def evaluate_holdout(self, X_val: pd.DataFrame, y_val: pd.Series, best_name: str):
        """Evaluate the saved training-fold winner on a fixed validation frame.

        This method is intentionally split-safe: it accepts the already
        reserved holdout split and scores the fitted production pipeline
        against it. The previous implementation re-split the full dataset
        inside the evaluation method, which was effectively a second
        train/validation draw and a small leak in the reporting flow.
        """
        estimator = self.get_estimator(best_name)
        pipeline = self.make_pipeline(estimator)
        # The production pipeline is already fitted in fit_production() on the
        # train fold; the holdout call here only loads and evaluates that same
        # model on the untouched validation frame.
        pipeline = joblib.load(self.config.best_model_path)
        y_pred = pipeline.predict(X_val)
        rmse = root_mean_squared_error(y_val, y_pred)
        logger.info("Holdout evaluation of %s: RMSE=%.4f", best_name, rmse)
        return {"rmse": round(rmse, 4)}, pipeline, X_val, y_val, y_pred

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def run(self, X: pd.DataFrame, y: pd.Series) -> dict[str, str | float]:
        """Execute benchmark -> tune -> select -> persist -> holdout eval.

        The final 20% holdout is carved off BEFORE any model is fitted or
        tuned, so the reported holdout RMSE is an honest, leak-free estimate
        of how the selected configuration generalises.
        """
        set_global_seed(self.config.random_seed)

        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=self.config.test_size_holdout,
            random_state=self.config.random_seed,
        )
        logger.info("Holdout reserved: %d train / %d eval rows", len(X_tr), len(X_va))

        # 1) Benchmark base models on the training fold only.
        cv_results = self.benchmark(X_tr, y_tr)
        cv_results.to_csv(self.config.cv_results_path, index=False)

        # 2) Tune the selected gradient-boosting family + RF on the same
        #    training fold only. This removes the evaluation leak that
        #    appeared when a second holdout was generated inside evaluation.
        tuning_results = self.tune(X_tr, y_tr)
        if not tuning_results.empty:
            tuning_results.to_csv(self.config.tuning_results_path, index=False)

        # 3) Rank and select the best model. The metric used here is the
        #    CV RMSE on the train/validation fold only.
        combined = pd.concat([cv_results, tuning_results], ignore_index=True)
        best_name = self.select_best(combined)
        combined.to_csv(self.config.outputs_dir / "combined_ranking.csv", index=False)

        # 4) Persist every base pipeline after fitting on the reserved training
        #    fold only. This preserves the production artifact layout while
        #    avoiding the old "fit the fallback models on the full dataset"
        #    behaviour that leaked the holdout targets into artifacts.
        self.fit_and_save_all(X_tr, y_tr)
        production = self.fit_production(X_tr, y_tr, best_name)

        # 5) Unbiased holdout evaluation using the same reserved validation fold.
        metrics, holdout_pipeline, X_va, y_va, y_pred = self.evaluate_holdout(
            X_va, y_va, best_name
        )
        metrics["best_model"] = best_name
        with open(self.config.final_metrics_path, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2)

        # 6) Persist the engineered matrices for inspection, now using the
        #    split-safe training fold instead of the full dataset.
        fe = production.named_steps["features"]
        X_engineered = fe.transform(X_tr)
        persist_processed(
            pd.concat([X_engineered, y_tr.reset_index(drop=True)], axis=1),
            self.config.processed_train_path, "engineered train",
        )
        return {
            "best_model": best_name,
            "cv_rmse": float(combined.sort_values("mean_rmse").iloc[0]["mean_rmse"]),
            "holdout_rmse": float(metrics["rmse"]),
        }
