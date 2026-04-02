import logging

import joblib
import numpy as np

from src.common.dataset import records_to_dataframe
from src.common.errors import ModelLoadError, ModelNotFoundError, PredictionError
from src.common.registry import LocalModelRegistry

logger = logging.getLogger(__name__)


class ModelManager:
    def __init__(self, registry: LocalModelRegistry) -> None:
        self.registry = registry
        self.model = None
        self.active_version: str | None = None

    def load_active_model(self) -> str | None:
        version = self.registry.get_active_version()
        if version is None:
            logger.warning("No active model version found in registry.")
            self.model = None
            self.active_version = None
            return None
        self.load_version(version)
        return version

    def load_version(self, version: str) -> str:
        try:
            model_path = self.registry.get_model_path(version)
            self.model = joblib.load(model_path)
            self.active_version = version
            logger.info("Loaded model version '%s'.", version)
            return version
        except ModelNotFoundError:
            raise
        except Exception as exc:
            raise ModelLoadError(f"Failed to load model version '{version}'.") from exc

    def predict(self, payload: dict) -> tuple[int, float, str]:
        if self.model is None or self.active_version is None:
            raise ModelLoadError("No active model is loaded.")
        try:
            prepared = records_to_dataframe([payload])
            prediction = int(self.model.predict(prepared)[0])
            probabilities = np.asarray(self.model.predict_proba(prepared))
            probability = float(probabilities[0, 1])
            return prediction, probability, self.active_version
        except Exception as exc:
            raise PredictionError("Prediction failed.") from exc
