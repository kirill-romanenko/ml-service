import logging
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import joblib
import optuna
from optuna.visualization import plot_optimization_history, plot_param_importances
from sklearn.pipeline import Pipeline

from src.common.config import Settings
from src.common.dataset import load_dataset, prepare_training_dataframe, split_features_target
from src.common.errors import ValidationError
from src.common.modeling import build_training_pipeline, evaluate_classifier_cv, generate_model_version
from src.common.registry import LocalModelRegistry

logger = logging.getLogger(__name__)

REQUIRED_METRICS = ("pr_auc", "roc_auc", "f1")


def _build_evaluation_strategy(cv_splits: int) -> str:
    return f"stratified_kfold_mean_n_splits_{cv_splits}"


def _build_optuna_model_params(trial: optuna.Trial, random_seed: int) -> dict:
    return {
        "iterations": trial.suggest_int("iterations", 300, 1500),
        "depth": trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "rsm": trial.suggest_float("rsm", 0.6, 1.0),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 100),
        "random_state": random_seed,
        "verbose": 0,
        "allow_writing_files": False,
        "task_type": "CPU",
        "auto_class_weights": "Balanced",
    }

def _validate_metrics(metrics: dict[str, float], settings: Settings) -> None:
    if metrics["pr_auc"] < settings.model_validation_min_pr_auc:
        raise ValidationError(
            "PR AUC "
            f"{metrics['pr_auc']:.4f} is below threshold {settings.model_validation_min_pr_auc:.4f}."
        )
    if metrics["f1"] < settings.model_validation_min_f1:
        raise ValidationError(
            f"F1 score {metrics['f1']:.4f} is below threshold {settings.model_validation_min_f1:.4f}."
        )
    if metrics["roc_auc"] < settings.model_validation_min_roc_auc:
        raise ValidationError(
            "ROC AUC "
            f"{metrics['roc_auc']:.4f} is below threshold {settings.model_validation_min_roc_auc:.4f}."
        )


def _load_active_metrics(
    registry: LocalModelRegistry,
    expected_evaluation_strategy: str,
) -> dict[str, float] | None:
    active_version = registry.get_active_version()
    if active_version is None:
        return None

    metadata = registry.get_metadata(active_version)
    metadata_metrics = metadata.get("metrics", {})
    missing_metrics = [metric_name for metric_name in REQUIRED_METRICS if metric_name not in metadata_metrics]
    if missing_metrics:
        raise ValidationError(
            "Active model metadata is incomplete. Missing metrics: "
            + ", ".join(sorted(missing_metrics))
            + "."
        )
    if metadata.get("evaluation_strategy") != expected_evaluation_strategy:
        raise ValidationError(
            "Active model metadata uses incompatible evaluation_strategy for automatic comparison."
        )
    return {metric_name: float(metadata_metrics[metric_name]) for metric_name in REQUIRED_METRICS}


def _is_candidate_better(
    candidate_metrics: dict[str, float],
    active_metrics: dict[str, float] | None,
    epsilon: float,
) -> bool:
    if active_metrics is None:
        return True

    for metric_name in ("pr_auc", "roc_auc", "f1"):
        difference = candidate_metrics[metric_name] - active_metrics[metric_name]
        if difference > epsilon:
            return True
        if difference < -epsilon:
            return False
    return False


def _build_metadata(version: str, metrics: dict[str, float], settings: Settings) -> dict:
    return {
        "version": version,
        "created_at": datetime.now(UTC).isoformat(),
        "metrics": metrics,
        "thresholds": {
            "pr_auc": settings.model_validation_min_pr_auc,
            "f1": settings.model_validation_min_f1,
            "roc_auc": settings.model_validation_min_roc_auc,
        },
        "evaluation_strategy": _build_evaluation_strategy(settings.cv_splits),
        "is_valid": True,
        "source_data_path": str(settings.dataset_path.as_posix()),
    }


def _fit_final_pipeline(features, target, random_seed: int, model_params: dict | None) -> Pipeline:
    pipeline = build_training_pipeline(random_seed, model_params=model_params)
    pipeline.fit(features, target)
    return pipeline


def _build_tuning_metadata(settings: Settings, best_params: dict | None, best_value: float | None) -> dict:
    return {
        "enabled": settings.enable_hyperparam_tuning,
        "n_trials": settings.optuna_n_trials if settings.enable_hyperparam_tuning else None,
        "cv_splits": settings.cv_splits,
        "best_params": best_params,
        "best_value": best_value,
        "optimized_metric": "pr_auc",
    }


def _select_candidate_configuration(
    settings: Settings,
    features,
    target,
) -> tuple[dict[str, float], dict | None, float | None, optuna.Study | None, dict]:
    logger.info("Evaluating baseline model with %s.", _build_evaluation_strategy(settings.cv_splits))
    baseline_pipeline = build_training_pipeline(settings.random_seed)
    baseline_metrics = evaluate_classifier_cv(
        baseline_pipeline,
        features,
        target,
        n_splits=settings.cv_splits,
        random_seed=settings.random_seed,
    )
    logger.info("Baseline CV metrics: %s", baseline_metrics)

    selection_summary = {
        "selected_source": "baseline",
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": None,
    }

    if not settings.enable_hyperparam_tuning:
        return baseline_metrics, None, None, None, selection_summary

    logger.info(
        "Running Optuna tuning with %s trials and %s CV splits.",
        settings.optuna_n_trials,
        settings.cv_splits,
    )
    best_params, best_value, study = _run_optuna_tuning(settings, features, target)
    logger.info("Optuna best params: %s", best_params)

    tuned_pipeline = build_training_pipeline(settings.random_seed, model_params=best_params)
    tuned_metrics = evaluate_classifier_cv(
        tuned_pipeline,
        features,
        target,
        n_splits=settings.cv_splits,
        random_seed=settings.random_seed,
    )
    logger.info("Tuned CV metrics: %s", tuned_metrics)
    selection_summary["tuned_metrics"] = tuned_metrics

    if _is_candidate_better(tuned_metrics, baseline_metrics, settings.model_comparison_epsilon):
        selection_summary["selected_source"] = "tuned"
        return tuned_metrics, best_params, best_value, study, selection_summary

    logger.info("Tuned model is not better than baseline. Using baseline parameters.")
    return baseline_metrics, None, None, None, selection_summary


def _run_optuna_tuning(settings: Settings, features, target) -> tuple[dict, float, optuna.Study]:
    def objective(trial: optuna.Trial) -> float:
        model_params = _build_optuna_model_params(trial, settings.random_seed)
        pipeline = build_training_pipeline(settings.random_seed, model_params=model_params)
        metrics = evaluate_classifier_cv(
            pipeline,
            features,
            target,
            n_splits=settings.cv_splits,
            random_seed=settings.random_seed,
        )
        return metrics["pr_auc"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=settings.optuna_n_trials)
    return study.best_params, float(study.best_value), study


def _save_optuna_artifacts(study: optuna.Study, version_dir: Path) -> dict[str, str]:
    optimization_history_path = version_dir / "optuna_optimization_history.html"
    param_importances_path = version_dir / "optuna_param_importances.html"
    plot_optimization_history(study).write_html(str(optimization_history_path))
    plot_param_importances(study).write_html(str(param_importances_path))
    return {
        "optuna_optimization_history": optimization_history_path.as_posix(),
        "optuna_param_importances": param_importances_path.as_posix(),
    }


def run_training(settings: Settings) -> str | None:
    logger.info("Loading dataset from '%s'.", settings.dataset_path)
    raw_dataset = load_dataset(str(settings.dataset_path))
    dataset = prepare_training_dataframe(raw_dataset)
    features, target = split_features_target(dataset)

    if target.value_counts().min() < settings.cv_splits:
        raise ValidationError(
            f"Dataset is too small for StratifiedKFold with n_splits={settings.cv_splits}."
        )

    evaluation_strategy = _build_evaluation_strategy(settings.cv_splits)
    metrics, best_params, best_value, study, selection_summary = _select_candidate_configuration(
        settings,
        features,
        target,
    )
    logger.info("Candidate CV metrics: %s", metrics)
    _validate_metrics(metrics, settings)

    registry = LocalModelRegistry(settings.model_registry_path)
    active_metrics = _load_active_metrics(registry, evaluation_strategy)
    if not _is_candidate_better(metrics, active_metrics, settings.model_comparison_epsilon):
        logger.info("Candidate model is not better than the active model. Skipping deployment.")
        return None

    logger.info("Candidate model passed selection. Training final model on full dataset.")
    final_pipeline = _fit_final_pipeline(features, target, settings.random_seed, best_params)
    version = generate_model_version()

    with TemporaryDirectory() as temp_dir:
        artifact_path = Path(temp_dir) / "model.joblib"
        joblib.dump(final_pipeline, artifact_path)
        metadata = _build_metadata(version, metrics, settings)
        metadata["hyperparameter_tuning"] = _build_tuning_metadata(settings, best_params, best_value)
        metadata["hyperparameter_tuning"]["selection"] = selection_summary
        metadata["artifacts"] = {}
        registry.register_model(version, artifact_path, metadata)
        version_dir = registry.models_path / version
        if study is not None:
            metadata["artifacts"] = _save_optuna_artifacts(study, version_dir)
        registry.update_metadata(version, metadata)
        registry.set_active_version(version)

    logger.info("Registered and activated model version '%s'.", version)
    _notify_inference(settings.train_notify_url, version)
    return version


def _notify_inference(notify_url: str, version: str) -> None:
    logger.info("Notifying inference service about model '%s'.", version)
    response = httpx.post(notify_url, json={"version": version}, timeout=30.0)
    response.raise_for_status()
