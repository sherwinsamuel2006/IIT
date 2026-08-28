"""CV-RMSE experiments: early stopping, expanded tuning, ensembling, log target.

Everything runs on the FULL training data using a repeated STRATIFIED
5-fold CV (5 repeats). The holdout is intentionally NOT used for any
decision -- only 5-fold CV drives model selection.

Experiments
-----------
1.  baseline_XGB_default          : default XGBoost (as in base benchmark)
2.  early_stopping_XGB            : 2000 trees, early_stopping_rounds=50,
                                    score only on an 80/20 inner split
3.  tuned_XGB_100t                : Optuna 100 trials (gamma, colsample_bylevel)
4.  tuned_LGBM_50t                : Optuna 50 trials
5.  tuned_CatBoost_50t            : Optuna 50 trials
6.  ensemble_avg_XGB_LGBM_CB      : mean of the three tuned GBDTs
7.  log1p_tuned_XGB               : np.log1p target, np.expm1 inversion
8.  ZeroHurdle_tuned (existing)   : previously tuned hurdle model
9.  Stack_tuned (existing)        : previously tuned stacking regressor

Final step: pick the LOWEST CV RMSE pipeline, fit it on all 150 train rows,
predict the 50-row test set, clip to [0,100], round to 3 decimals and save
``outputs/submissions/TeamName.csv``.
"""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBRegressor

from src.config import config
from src.feature_engineering import FeatureEngineer
from src.preprocessing import Preprocessor
from src.train import ModelFactory, RepeatedStratifiedKFold, Trainer
from src.utils import load_raw_dataframe, set_global_seed

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("experiments")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = config.random_seed
set_global_seed(SEED)
NEG_RMSE = "neg_root_mean_squared_error"

train_df = load_raw_dataframe(config.raw_train_path, config)
test_df = load_raw_dataframe(config.raw_test_path, config)
X = train_df[config.feature_columns]
y = train_df[config.target_column]
X_test = test_df[config.feature_columns]

trainer = Trainer(config)
factory = trainer.factory

EVAL_CV = RepeatedStratifiedKFold(config.cv_n_splits, config.cv_n_repeats, SEED)
TUNE_CV = RepeatedStratifiedKFold(config.tuning_cv_folds, config.tuning_cv_repeats, SEED)

results: list[dict] = []


def make_pipeline(model):
    return trainer.make_pipeline(model)


def build_transforms():
    fe = FeatureEngineer(
        build_domain_features=config.build_domain_features,
        build_interaction_features=config.build_interaction_features,
        polynomial_degree=config.polynomial_degree,
        interaction_only=config.interaction_only,
        use_feature_selection=config.use_feature_selection,
        max_features_selected=config.max_features_selected,
    )
    prep = Preprocessor(scaling=config.scaling, drop_duplicates=config.drop_duplicates)
    return fe, prep


def log_result(name, rmses, predict_test):
    rmses = np.asarray(rmses)
    logger.info(
        "%-34s CV RMSE = %.4f +/- %.4f  (min %.3f, max %.3f, range %.3f, n=%d)",
        name, rmses.mean(), rmses.std(), rmses.min(), rmses.max(),
        rmses.max() - rmses.min(), len(rmses),
    )
    results.append({
        "experiment": name,
        "cv_rmse": round(float(rmses.mean()), 4),
        "std": round(float(rmses.std()), 4),
        "predict_test": predict_test,
    })


def crossval_experiment(name, model):
    """Repeated stratified CV via sklearn cross_val_score."""
    scores = cross_val_score(make_pipeline(model), X, y, cv=EVAL_CV,
                             scoring=NEG_RMSE, n_jobs=1)
    rmses = -scores

    def predict_test():
        pipe = make_pipeline(model)
        pipe.fit(X, y)
        return np.clip(np.asarray(pipe.predict(X_test)), 0.0, 100.0)

    log_result(name, rmses, predict_test)


def manual_cv_experiment(name, fit_predict, predict_test):
    """Repeated stratified CV with a custom fit/predict callable."""
    rmses = []
    for tr, va in EVAL_CV.split(X, y):
        pred = np.asarray(fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[va]))
        pred = np.clip(pred, 0.0, 100.0)
        rmses.append(float(np.sqrt(mean_squared_error(y.iloc[va], pred))))
    log_result(name, rmses, predict_test)


def tune_model(name, n_trials):
    builder = factory.tuned_models()[name]

    def objective(trial):
        params = Trainer._suggest_params(trial, builder)
        model = builder(params)
        scores = cross_val_score(make_pipeline(model), X, y, cv=TUNE_CV,
                                 scoring=NEG_RMSE, n_jobs=1)
        return float(-scores.mean())

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        study_name=f"exp_{name}",
    )
    study.optimize(objective, n_trials=n_trials)
    logger.info("  Tuned %-12s best CV RMSE = %.4f", name, study.best_value)
    return study.best_params, study.best_value


# ---------------------------------------------------------------------------
# 1. Baseline default XGBoost
# ---------------------------------------------------------------------------
crossval_experiment("baseline_XGB_default", factory.base_models()["XGBoost"])

# ---------------------------------------------------------------------------
# 2. Early stopping XGBoost (score ONLY on the inner 80/20 validation split)
# ---------------------------------------------------------------------------
ES_XGB_PARAMS = dict(
    n_estimators=2000, learning_rate=0.05, max_depth=4,
    subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
    tree_method="hist", random_state=SEED, n_jobs=-1, verbosity=0,
    early_stopping_rounds=50,
)


def early_stopping_experiment():
    rmses = []
    for tr_idx, _ in EVAL_CV.split(X, y):
        X_sub, y_sub = X.iloc[tr_idx], y.iloc[tr_idx]
        tr2, va2 = train_test_split(
            np.arange(len(tr_idx)), test_size=0.2,
            stratify=(y_sub == 0).astype(int).to_numpy(), random_state=SEED,
        )
        X_tr, y_tr = X_sub.iloc[tr2], y_sub.iloc[tr2]
        X_va, y_va = X_sub.iloc[va2], y_sub.iloc[va2]
        fe, prep = build_transforms()
        X_tr_e = prep.fit_transform(fe.fit_transform(X_tr, y_tr))
        X_va_e = prep.transform(fe.transform(X_va))
        model = XGBRegressor(**ES_XGB_PARAMS)
        model.fit(X_tr_e, y_tr, eval_set=[(X_va_e, y_va)], verbose=False)
        pred = np.clip(model.predict(X_va_e), 0.0, 100.0)
        rmses.append(float(np.sqrt(mean_squared_error(y_va, pred))))

    def predict_test():
        fe, prep = build_transforms()
        X_e = prep.fit_transform(fe.fit_transform(X, y))
        X_test_e = prep.transform(fe.transform(X_test))
        model = XGBRegressor(**ES_XGB_PARAMS)
        model.fit(X_e, y, eval_set=[(X_e, y)], verbose=False)
        return np.clip(model.predict(X_test_e), 0.0, 100.0)

    log_result("early_stopping_XGB", rmses, predict_test)


early_stopping_experiment()

# ---------------------------------------------------------------------------
# 3-5. Optuna tuning (XGB 100 trials, LGBM/CatBoost 50 trials)
# ---------------------------------------------------------------------------
xgb_params, _ = tune_model("XGBoost", config.n_trials_per_model)
lgb_params, _ = tune_model("LightGBM", 50)
cat_params, _ = tune_model("CatBoost", 50)

xgb_model = factory.tuned_models()["XGBoost"](xgb_params)
lgb_model = factory.tuned_models()["LightGBM"](lgb_params)
cat_model = factory.tuned_models()["CatBoost"](cat_params)

crossval_experiment("tuned_XGB_100t", xgb_model)
crossval_experiment("tuned_LGBM_50t", lgb_model)
crossval_experiment("tuned_CatBoost_50t", cat_model)

# ---------------------------------------------------------------------------
# 6. Ensemble: average of the three tuned GBDTs
# ---------------------------------------------------------------------------


def ensemble_fit_predict(X_tr, y_tr, X_va):
    preds = []
    for m in (xgb_model, lgb_model, cat_model):
        pipe = make_pipeline(m)
        pipe.fit(X_tr, y_tr)
        preds.append(np.asarray(pipe.predict(X_va)))
    return np.mean(preds, axis=0)


def ensemble_predict_test():
    preds = []
    for m in (xgb_model, lgb_model, cat_model):
        pipe = make_pipeline(m)
        pipe.fit(X, y)
        preds.append(np.asarray(pipe.predict(X_test)))
    return np.clip(np.mean(preds, axis=0), 0.0, 100.0)


manual_cv_experiment("ensemble_avg_XGB_LGBM_CB", ensemble_fit_predict,
                     ensemble_predict_test)

# ---------------------------------------------------------------------------
# 7. Log transform: np.log1p(yield) target, np.expm1 inversion
# ---------------------------------------------------------------------------


def log_fit_predict(X_tr, y_tr, X_va):
    fe, prep = build_transforms()
    X_tr_e = prep.fit_transform(fe.fit_transform(X_tr, np.log1p(y_tr)))
    X_va_e = prep.transform(fe.transform(X_va))
    model = XGBRegressor(**{**xgb_params, "random_state": SEED})
    model.fit(X_tr_e, np.log1p(y_tr))
    return np.expm1(model.predict(X_va_e))


def log_predict_test():
    fe, prep = build_transforms()
    X_e = prep.fit_transform(fe.fit_transform(X, np.log1p(y)))
    X_test_e = prep.transform(fe.transform(X_test))
    model = XGBRegressor(**{**xgb_params, "random_state": SEED})
    model.fit(X_e, np.log1p(y))
    return np.clip(np.expm1(model.predict(X_test_e)), 0.0, 100.0)


manual_cv_experiment("log1p_tuned_XGB", log_fit_predict, log_predict_test)

# ---------------------------------------------------------------------------
# 8-9. Reference: previously tuned ZeroHurdle and Stacking regressor
# ---------------------------------------------------------------------------
if config.tuning_results_path.exists():
    tuning_df = pd.read_csv(config.tuning_results_path)

    def load_params(name):
        row = tuning_df[tuning_df["model"] == name].iloc[0]
        return json.loads(row["params"])

    crossval_experiment(
        "ZeroHurdle_tuned (existing)",
        factory.tuned_models()["ZeroHurdle"](load_params("ZeroHurdle_tuned")),
    )
    crossval_experiment(
        "Stack_tuned (existing)",
        factory.stack_builder()(load_params("Stack_tuned")),
    )
else:
    logger.warning("tuning_results.csv missing; skipping existing-model refs")

# ---------------------------------------------------------------------------
# Summary + winner
# ---------------------------------------------------------------------------
summary = pd.DataFrame([{k: v for k, v in r.items() if k != "predict_test"}
                        for r in results])
summary = summary.sort_values("cv_rmse").reset_index(drop=True)
print("\n" + "=" * 78)
print("CV RMSE ranking (repeated STRATIFIED 5-fold x 5, full train set)")
print("=" * 78)
print(summary.to_string(index=False))
print("=" * 78)

winner = min(results, key=lambda r: r["cv_rmse"])
logger.info("WINNER: %s (CV RMSE = %.4f)", winner["experiment"], winner["cv_rmse"])

# ---------------------------------------------------------------------------
# Final submission
# ---------------------------------------------------------------------------
pred_test = np.asarray(winner["predict_test"]())
pred_test = np.clip(pred_test, 0.0, 100.0)
pred_test = np.round(pred_test, 3)

submission = pd.DataFrame({"id": np.arange(len(pred_test)),
                           "overall_yield": pred_test})
out_path = config.submissions_dir / "TeamName.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
submission.to_csv(out_path, index=False)
logger.info("Submission written -> %s (rows=%d)", out_path, len(submission))
