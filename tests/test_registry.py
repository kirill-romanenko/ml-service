import json
from pathlib import Path

import joblib
import pytest

from src.common.errors import ModelNotFoundError


def _metadata(version: str) -> dict:
    return {
        "version": version,
        "created_at": "2026-04-02T12:00:00Z",
        "metrics": {"pr_auc": 0.7, "f1": 0.5, "roc_auc": 0.8},
        "thresholds": {"pr_auc": 0.6, "f1": 0.4, "roc_auc": 0.7},
        "evaluation_strategy": "stratified_kfold_3_mean",
        "is_valid": True,
        "source_data_path": "data/raw/Telecom_Customer_Churn.csv",
    }


def test_register_model_updates_manifest(temp_registry, tmp_path):
    artifact_path = tmp_path / "artifact.joblib"
    joblib.dump({"model": "stub"}, artifact_path)

    temp_registry.register_model("20260402T120000Z", artifact_path, _metadata("20260402T120000Z"))

    manifest = json.loads((temp_registry.root_path / "registry.json").read_text(encoding="utf-8"))
    assert manifest["versions"][0]["version"] == "20260402T120000Z"
    assert Path(temp_registry.get_model_path("20260402T120000Z")).exists()


def test_set_active_version_switches_model(temp_registry, tmp_path):
    artifact_path = tmp_path / "artifact.joblib"
    joblib.dump({"model": "stub"}, artifact_path)
    temp_registry.register_model("20260402T120000Z", artifact_path, _metadata("20260402T120000Z"))

    temp_registry.set_active_version("20260402T120000Z")

    assert temp_registry.get_active_version() == "20260402T120000Z"


def test_get_model_path_raises_for_unknown_version(temp_registry):
    with pytest.raises(ModelNotFoundError):
        temp_registry.get_model_path("missing")
