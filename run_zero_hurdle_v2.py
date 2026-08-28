"""ZeroHurdle retune under stratified CV + optional ensemble + final submission.

1. Retune ZeroHurdle (Optuna, 100 trials) under the repeated STRATIFIED CV.
2. If retuned CV RMSE <= 15.5 -> use ZeroHurdle for the final submission.
3. If retuned CV RMSE > 15.5  -> also evaluate the ensemble
   ZeroHurdle + Stack_tuned + EnsembleAvg(3 GBDTs) and keep the better one.
4. Train the chosen pipeline on ALL 150 rows, predict the 50-row test set,
   clip to [0,100], round to 3 decimals, save outputs/submissions/TeamName.csv.
5. Print the final CV RMSE and the first 10 rows of the submission.

The holdout set is never used; all decisions use stratified CV.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

from src.config import config
from src.train import ModelFactory, RepeatedStratifiedKFold, Trainer
from src.utils import load_raw_dataframe, set_global_seed

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("zhv2")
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


def make_pipeline(model):
    return trainer.make_pipeline(model)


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
        study_name=f"zhv2_{name}",
    )
    study.optimize(objective, n_trials=n_trials)
    logger.info("Tuned %-12s CV RMSE = %.4f", name, study.best_value)
    return study.best_params, study.best_value


def cv_rmse_crossval(model):
    scores = cross_val_score(make_pipeline(model), X, y, cv=EVAL_CV,
                             scoring=NEG_RMSE, n_jobs=1)
    rmses = -scores
    return rmses


def cv_rmse_manual(fit_predict):
    rmses = []
    for tr, va in EVAL_CV.split(X, y):
        pred = np.asarray(fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[va]))
        pred = np.clip(pred, 0.0, 100.0)
        rmses.append(float(np.sqrt(mean_squared_error(y.iloc[va], pred))))
    return np.asarray(rmses)


def report(name, rmses):
    rmses = np.asarray(rmses)
    logger.info(
        "%-40s CV RMSE = %.4f +/- %.4f  (min %.3f, max %.3f, range %.3f)",
        name, rmses.mean(), rmses.std(), rmses.min(), rmses.max(),
        rmses.max() - rmses.min(),
    )
    return float(rmses.mean())


# ---------------------------------------------------------------------------
# 1. Retune ZeroHurdle under stratified CV (100 trials)
# ---------------------------------------------------------------------------
zh_params, zh_tune_rmse = tune_model("ZeroHurdle", config.n_trials_per_model)
print("\nZeroHurdle retuned params:", json.dumps(zh_params, indent=2))
print(f"ZeroHurdle tuning CV RMSE (stratified 5-fold): {zh_tune_rmse:.4f}")

zh_model = factory.tuned_models()["ZeroHurdle"](zh_params)
zh_rmses = cv_rmse_crossval(zh_model)
zh_mean = report("ZeroHurdle_retuned", zh_rmses)

winner_kind = "ZeroHurdle_retuned"
winner_models = [zh_model]
winner_rmses = zh_rmses

# ---------------------------------------------------------------------------
# 2/3. Decision gate + optional ensemble
# ---------------------------------------------------------------------------
if zh_mean <= 15.5:
    logger.info("ZeroHurdle CV RMSE <= 15.5 -> using it for the final submission.")
else:
    logger.info("ZeroHurdle CV RMSE > 15.5 -> testing 5-model ensemble.")

    xgb_params, _ = tune_model("XGBoost", config.n_trials_per_model)
    lgb_params, _ = tune_model("LightGBM", 50)
    cat_params, _ = tune_model("CatBoost", 50)
    xgb_m = factory.tuned_models()["XGBoost"](xgb_params)
    lgb_m = factory.tuned_models()["LightGBM"](lgb_params)
    cat_m = factory.tuned_models()["CatBoost"](cat_params)

    tuning_df = pd.read_csv(config.tuning_results_path)
    stack_row = tuning_df[tuning_df["model"] == "Stack_tuned"].iloc[0]
    stack_params = json.loads(stack_row["params"])
    stack_m = factory.stack_builder()(stack_params)

    ens_models = [zh_model, stack_m, xgb_m, lgb_m, cat_m]

    def ens_fit_predict(X_tr, y_tr, X_va):
        preds = []
        for m in ens_models:
            pipe = make_pipeline(m)
            pipe.fit(X_tr, y_tr)
            preds.append(np.asarray(pipe.predict(X_va)))
        return np.mean(preds, axis=0)

    ens_rmses = cv_rmse_manual(ens_fit_predict)
    ens_mean = report("ensemble_ZH_Stack_GBMavg", ens_rmses)

    if ens_mean < zh_mean:
        winner_kind = "ensemble_ZH_Stack_GBMavg"
        winner_models = ens_models
        winner_rmses = ens_rmses
        logger.info("Ensemble wins (%.4f < %.4f).", ens_mean, zh_mean)
    else:
        logger.info("ZeroHurdle wins (%.4f <= %.4f).", zh_mean, ens_mean)

# ---------------------------------------------------------------------------
# 4. Train winner on ALL 150 rows and predict the 50-row test set
# ---------------------------------------------------------------------------
if len(winner_models) == 1:
    pipe = make_pipeline(winner_models[0])
    pipe.fit(X, y)
    pred_test = np.clip(np.asarray(pipe.predict(X_test)), 0.0, 100.0)
else:
    preds = []
    for m in winner_models:
        pipe = make_pipeline(m)
        pipe.fit(X, y)
        preds.append(np.asarray(pipe.predict(X_test)))
    pred_test = np.clip(np.mean(preds, axis=0), 0.0, 100.0)

pred_test = np.round(pred_test, 3)
submission = pd.DataFrame({"id": np.arange(len(pred_test)),
                           "overall_yield": pred_test})
out_path = config.submissions_dir / "TeamName.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
submission.to_csv(out_path, index=False)

# ---------------------------------------------------------------------------
# 5. Final report
# ---------------------------------------------------------------------------
final_mean = report(winner_kind, winner_rmses)
print("\n" + "=" * 78)
print(f"FINAL CHOSEN MODEL : {winner_kind}")
print(f"FINAL CV RMSE      : {final_mean:.4f}")
print(f"Submission saved   : {out_path}")
print("=" * 78)
print("First 10 rows of submission:")
print(submission.head(10).to_string(index=False))
