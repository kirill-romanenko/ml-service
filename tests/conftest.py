from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.common.config import get_settings
from src.common.registry import LocalModelRegistry
from src.inference.app import app, model_manager, registry


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def sample_record():
    return {
        "customerID": "0001-A",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 24,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "Yes",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 70.5,
        "TotalCharges": "100.1",
        "Churn": "No",
    }


@pytest.fixture
def temp_registry(tmp_path):
    return LocalModelRegistry(tmp_path / "model_registry")


@pytest.fixture
def client(tmp_path):
    registry_path = Path(tmp_path) / "model_registry"
    registry.root_path = registry_path
    registry.models_path = registry_path / "models"
    registry.manifest_path = registry_path / "registry.json"
    registry._ensure_layout()
    model_manager.registry = registry
    model_manager.model = None
    model_manager.active_version = None
    with TestClient(app) as test_client:
        yield test_client
