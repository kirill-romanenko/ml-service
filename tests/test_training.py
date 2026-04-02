import json

import joblib
import pandas as pd
import pytest

from src.common.config import Settings
from src.common.errors import ValidationError
from src.common.registry import LocalModelRegistry
from src.training import service as training_service


class DummyPipeline:
    def fit(self, features, target):
        return self


class DummyStudy:
    pass


def _dataset_rows(sample_record):
    rows = []
    for index in range(9):
        rows.append(
            {
                **sample_record,
                "customerID": f"000{index}-A",
                "tenure": 12 + index,
                "MonthlyCharges": 60.0 + index,
                "TotalCharges": f"{100.0 + index}",
                "Churn": "No" if index % 2 == 0 else "Yes",
            }
        )
    return rows


def _metric_payload(pr_auc: float, roc_auc: float, f1: float) -> dict:
    return {
        "accuracy": 0.75,
        "pr_auc": pr_auc,
        "f1": f1,
        "precision": 0.72,
        "recall": 0.71,
        "roc_auc": roc_auc,
    }


def _metadata(version: str, pr_auc: float, roc_auc: float, f1: float, cv_splits: int = 3) -> dict:
    return {
        "version": version,
        "created_at": "2026-04-02T12:00:00Z",
        "metrics": _metric_payload(pr_auc=pr_auc, roc_auc=roc_auc, f1=f1),
        "thresholds": {"pr_auc": 0.6, "roc_auc": 0.7, "f1": 0.4},
        "evaluation_strategy": f"stratified_kfold_mean_n_splits_{cv_splits}",
        "hyperparameter_tuning": {
            "enabled": False,
            "n_trials": None,
            "cv_splits": cv_splits,
            "best_params": None,
            "best_value": None,
            "optimized_metric": "pr_auc",
        },
        "is_valid": True,
        "source_data_path": "data/raw/Telecom_Customer_Churn.csv",
    }


def _settings(dataset_path, registry_path, **overrides):
    params = {
        "dataset_path": dataset_path,
        "model_registry_path": registry_path,
        "train_notify_url": "http://testserver/models/reload",
        "enable_hyperparam_tuning": False,
        "optuna_n_trials": 30,
        "cv_splits": 3,
    }
    params.update(overrides)
    return Settings(
        **params,
    )


def test_run_training_uses_env_cv_splits_without_tuning(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"
    observed = {}

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())

    def fake_evaluate_classifier_cv(*args, **kwargs):
        observed["n_splits"] = kwargs["n_splits"]
        return _metric_payload(pr_auc=0.8, roc_auc=0.9, f1=0.7)

    monkeypatch.setattr(training_service, "evaluate_classifier_cv", fake_evaluate_classifier_cv)
    monkeypatch.setattr(training_service, "_notify_inference", lambda *args, **kwargs: None)
    monkeypatch.setattr(joblib, "dump", lambda model, path: path.write_bytes(b"model"))

    version = training_service.run_training(_settings(dataset_path, registry_path, cv_splits=4))

    manifest = json.loads((registry_path / "registry.json").read_text(encoding="utf-8"))
    metadata = json.loads((registry_path / "models" / version / "metadata.json").read_text(encoding="utf-8"))
    assert observed["n_splits"] == 4
    assert manifest["active_version"] == version
    assert metadata["evaluation_strategy"] == "stratified_kfold_mean_n_splits_4"
    assert metadata["hyperparameter_tuning"]["enabled"] is False


def test_run_training_uses_optuna_with_env_settings(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"
    observed = {}

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())

    def fake_run_optuna_tuning(settings, features, target):
        observed["optuna_n_trials"] = settings.optuna_n_trials
        observed["cv_splits"] = settings.cv_splits
        return {"depth": 8, "iterations": 500}, 0.88, DummyStudy()

    metric_calls = iter(
        [
            _metric_payload(pr_auc=0.8, roc_auc=0.85, f1=0.7),
            _metric_payload(pr_auc=0.88, roc_auc=0.91, f1=0.73),
        ]
    )

    def fake_evaluate_classifier_cv(*args, **kwargs):
        observed["candidate_n_splits"] = kwargs["n_splits"]
        return next(metric_calls)

    def fake_save_optuna_artifacts(study, version_dir):
        (version_dir / "optuna_optimization_history.html").write_text("history", encoding="utf-8")
        (version_dir / "optuna_param_importances.html").write_text("importances", encoding="utf-8")
        return {
            "optuna_optimization_history": (version_dir / "optuna_optimization_history.html").as_posix(),
            "optuna_param_importances": (version_dir / "optuna_param_importances.html").as_posix(),
        }

    monkeypatch.setattr(training_service, "_run_optuna_tuning", fake_run_optuna_tuning)
    monkeypatch.setattr(training_service, "evaluate_classifier_cv", fake_evaluate_classifier_cv)
    monkeypatch.setattr(training_service, "_save_optuna_artifacts", fake_save_optuna_artifacts)
    monkeypatch.setattr(training_service, "_notify_inference", lambda *args, **kwargs: None)
    monkeypatch.setattr(joblib, "dump", lambda model, path: path.write_bytes(b"model"))

    version = training_service.run_training(
        _settings(
            dataset_path,
            registry_path,
            cv_splits=4,
            enable_hyperparam_tuning=True,
            optuna_n_trials=17,
        )
    )

    metadata = json.loads((registry_path / "models" / version / "metadata.json").read_text(encoding="utf-8"))
    assert observed["optuna_n_trials"] == 17
    assert observed["cv_splits"] == 4
    assert observed["candidate_n_splits"] == 4
    assert metadata["hyperparameter_tuning"]["enabled"] is True
    assert metadata["hyperparameter_tuning"]["n_trials"] == 17
    assert metadata["hyperparameter_tuning"]["best_params"] == {"depth": 8, "iterations": 500}
    assert metadata["hyperparameter_tuning"]["best_value"] == 0.88
    assert metadata["hyperparameter_tuning"]["optimized_metric"] == "pr_auc"
    assert metadata["hyperparameter_tuning"]["selection"]["selected_source"] == "tuned"
    assert metadata["hyperparameter_tuning"]["selection"]["baseline_metrics"]["pr_auc"] == 0.8
    assert metadata["hyperparameter_tuning"]["selection"]["tuned_metrics"]["pr_auc"] == 0.88
    assert metadata["artifacts"]["optuna_optimization_history"].endswith("optuna_optimization_history.html")
    assert metadata["artifacts"]["optuna_param_importances"].endswith("optuna_param_importances.html")


def test_run_training_falls_back_to_baseline_when_tuned_metrics_are_worse(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())

    def fake_run_optuna_tuning(settings, features, target):
        return {"depth": 8, "iterations": 500}, 0.88, DummyStudy()

    metric_calls = iter(
        [
            _metric_payload(pr_auc=0.84, roc_auc=0.86, f1=0.72),
            _metric_payload(pr_auc=0.8, roc_auc=0.87, f1=0.75),
        ]
    )

    monkeypatch.setattr(training_service, "_run_optuna_tuning", fake_run_optuna_tuning)
    monkeypatch.setattr(training_service, "evaluate_classifier_cv", lambda *args, **kwargs: next(metric_calls))
    monkeypatch.setattr(training_service, "_notify_inference", lambda *args, **kwargs: None)
    monkeypatch.setattr(joblib, "dump", lambda model, path: path.write_bytes(b"model"))

    version = training_service.run_training(
        _settings(
            dataset_path,
            registry_path,
            enable_hyperparam_tuning=True,
            optuna_n_trials=17,
        )
    )

    metadata = json.loads((registry_path / "models" / version / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["metrics"]["pr_auc"] == 0.84
    assert metadata["hyperparameter_tuning"]["best_params"] is None
    assert metadata["hyperparameter_tuning"]["best_value"] is None
    assert metadata["hyperparameter_tuning"]["selection"]["selected_source"] == "baseline"
    assert metadata["hyperparameter_tuning"]["selection"]["baseline_metrics"]["pr_auc"] == 0.84
    assert metadata["hyperparameter_tuning"]["selection"]["tuned_metrics"]["pr_auc"] == 0.8
    assert metadata["artifacts"] == {}


def test_run_training_stops_on_bad_metrics(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())
    monkeypatch.setattr(
        training_service,
        "evaluate_classifier_cv",
        lambda *args, **kwargs: _metric_payload(pr_auc=0.1, roc_auc=0.2, f1=0.2),
    )

    with pytest.raises(ValidationError):
        training_service.run_training(_settings(dataset_path, registry_path))


def test_run_training_skips_deploy_when_pr_auc_is_worse(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"
    registry = LocalModelRegistry(registry_path)
    artifact_path = tmp_path / "artifact.joblib"
    artifact_path.write_bytes(b"old-model")
    registry.register_model("active-v1", artifact_path, _metadata("active-v1", pr_auc=0.85, roc_auc=0.8, f1=0.7))
    registry.set_active_version("active-v1")

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())
    monkeypatch.setattr(
        training_service,
        "evaluate_classifier_cv",
        lambda *args, **kwargs: _metric_payload(pr_auc=0.8, roc_auc=0.95, f1=0.9),
    )

    version = training_service.run_training(_settings(dataset_path, registry_path))

    manifest = json.loads((registry_path / "registry.json").read_text(encoding="utf-8"))
    assert version is None
    assert manifest["active_version"] == "active-v1"


def test_run_training_uses_roc_auc_tiebreak(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"
    registry = LocalModelRegistry(registry_path)
    artifact_path = tmp_path / "artifact.joblib"
    artifact_path.write_bytes(b"old-model")
    registry.register_model("active-v1", artifact_path, _metadata("active-v1", pr_auc=0.8, roc_auc=0.7, f1=0.6))
    registry.set_active_version("active-v1")

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())
    monkeypatch.setattr(
        training_service,
        "evaluate_classifier_cv",
        lambda *args, **kwargs: _metric_payload(pr_auc=0.8, roc_auc=0.9, f1=0.6),
    )
    monkeypatch.setattr(training_service, "_notify_inference", lambda *args, **kwargs: None)
    monkeypatch.setattr(joblib, "dump", lambda model, path: path.write_bytes(b"model"))

    version = training_service.run_training(_settings(dataset_path, registry_path))

    manifest = json.loads((registry_path / "registry.json").read_text(encoding="utf-8"))
    assert version is not None
    assert manifest["active_version"] == version


def test_run_training_blocks_legacy_active_metadata(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"
    registry = LocalModelRegistry(registry_path)
    artifact_path = tmp_path / "artifact.joblib"
    artifact_path.write_bytes(b"old-model")
    registry.register_model(
        "legacy-v1",
        artifact_path,
        {
            "version": "legacy-v1",
            "created_at": "2026-04-02T12:00:00Z",
            "metrics": {"f1": 0.7, "roc_auc": 0.8},
            "thresholds": {"f1": 0.4, "roc_auc": 0.7},
            "is_valid": True,
            "source_data_path": "data/raw/Telecom_Customer_Churn.csv",
        },
    )
    registry.set_active_version("legacy-v1")

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())
    monkeypatch.setattr(
        training_service,
        "evaluate_classifier_cv",
        lambda *args, **kwargs: _metric_payload(pr_auc=0.9, roc_auc=0.9, f1=0.8),
    )

    with pytest.raises(ValidationError, match="Missing metrics"):
        training_service.run_training(_settings(dataset_path, registry_path))


def test_run_training_blocks_mismatched_evaluation_strategy(tmp_path, sample_record, monkeypatch):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"
    registry = LocalModelRegistry(registry_path)
    artifact_path = tmp_path / "artifact.joblib"
    artifact_path.write_bytes(b"old-model")
    registry.register_model(
        "active-v1",
        artifact_path,
        _metadata("active-v1", pr_auc=0.8, roc_auc=0.7, f1=0.6, cv_splits=3),
    )
    registry.set_active_version("active-v1")

    monkeypatch.setattr(training_service, "build_training_pipeline", lambda *args, **kwargs: DummyPipeline())
    monkeypatch.setattr(
        training_service,
        "evaluate_classifier_cv",
        lambda *args, **kwargs: _metric_payload(pr_auc=0.9, roc_auc=0.9, f1=0.8),
    )

    with pytest.raises(ValidationError, match="evaluation_strategy"):
        training_service.run_training(_settings(dataset_path, registry_path, cv_splits=4))


def test_run_training_raises_when_dataset_too_small_for_env_cv_splits(tmp_path, sample_record):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(_dataset_rows(sample_record)[:4]).to_csv(dataset_path, index=False)
    registry_path = tmp_path / "registry"

    with pytest.raises(ValidationError, match="n_splits=4"):
        training_service.run_training(_settings(dataset_path, registry_path, cv_splits=4))
