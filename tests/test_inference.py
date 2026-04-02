import joblib

from src.inference.app import model_manager, registry


class StubModel:
    def predict(self, dataframe):
        return [1]

    def predict_proba(self, dataframe):
        return [[0.1, 0.9]]


def _register_stub_model(tmp_path):
    artifact_path = tmp_path / "artifact.joblib"
    joblib.dump(StubModel(), artifact_path)
    registry.register_model(
        "20260402T120000Z",
        artifact_path,
        {
            "version": "20260402T120000Z",
            "created_at": "2026-04-02T12:00:00Z",
            "metrics": {"f1": 0.8, "roc_auc": 0.9},
            "thresholds": {"f1": 0.4, "roc_auc": 0.7},
            "is_valid": True,
            "source_data_path": "data/raw/Telecom_Customer_Churn.csv",
        },
    )
    registry.set_active_version("20260402T120000Z")
    model_manager.load_active_model()


def _payload():
    return {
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
        "TotalCharges": 100.1,
    }


def test_health_endpoint_returns_200(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_prediction(client, tmp_path):
    _register_stub_model(tmp_path)

    response = client.post("/predict", json=_payload())

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert response.json()["model_version"] == "20260402T120000Z"


def test_predict_returns_422_for_invalid_payload(client):
    response = client.post("/predict", json={"gender": "Female"})

    assert response.status_code == 422


def test_reload_endpoint_reloads_specific_version(client, tmp_path):
    _register_stub_model(tmp_path)

    response = client.post("/models/reload", json={"version": "20260402T120000Z"})

    assert response.status_code == 200
    assert response.json()["active_version"] == "20260402T120000Z"


def test_predict_without_model_returns_error(client):
    response = client.post("/predict", json=_payload())

    assert response.status_code == 503
