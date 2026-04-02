from collections.abc import Sequence
from datetime import UTC, datetime

from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.common.preprocessing import build_preprocessor


def build_model(random_seed: int, model_params: dict | None = None) -> CatBoostClassifier:
    params = {
        "random_state": random_seed,
        "verbose": 0,
        "task_type": "CPU",
        "allow_writing_files": False,
        "auto_class_weights": "Balanced",
    }
    if model_params:
        params.update(model_params)
    return CatBoostClassifier(**params)


def build_training_pipeline(random_seed: int, model_params: dict | None = None) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", build_model(random_seed=random_seed, model_params=model_params)),
        ]
    )


def evaluate_classifier(model: Pipeline, features, target) -> dict[str, float]:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "pr_auc": float(average_precision_score(target, probabilities)),
        "f1": float(f1_score(target, predictions, average="macro")),
        "precision": float(precision_score(target, predictions, average="macro")),
        "recall": float(recall_score(target, predictions, average="macro")),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }


def evaluate_classifier_cv(
    pipeline: Pipeline,
    features,
    target,
    n_splits: int,
    random_seed: int,
) -> dict[str, float]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    fold_metrics: list[dict[str, float]] = []

    for train_index, valid_index in splitter.split(features, target):
        fold_pipeline = clone(pipeline)
        x_train = features.iloc[train_index]
        x_valid = features.iloc[valid_index]
        y_train = target.iloc[train_index]
        y_valid = target.iloc[valid_index]
        fold_pipeline.fit(x_train, y_train)
        fold_metrics.append(evaluate_classifier(fold_pipeline, x_valid, y_valid))

    return _mean_metrics(fold_metrics)


def _mean_metrics(metrics_by_fold: Sequence[dict[str, float]]) -> dict[str, float]:
    metric_names = metrics_by_fold[0].keys()
    return {
        metric_name: float(
            sum(metrics[metric_name] for metrics in metrics_by_fold) / len(metrics_by_fold)
        )
        for metric_name in metric_names
    }


def generate_model_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
