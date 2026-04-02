from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    dataset_path: Path = Path("data/raw/Telecom_Customer_Churn.csv")
    model_registry_path: Path = Path("model_registry")
    cv_splits: int = 3
    model_validation_min_pr_auc: float = 0.65
    model_validation_min_f1: float = 0.45
    model_validation_min_roc_auc: float = 0.75
    model_comparison_epsilon: float = 0.000001
    enable_hyperparam_tuning: bool = False
    optuna_n_trials: int = 30
    random_seed: int = 42
    inference_host: str = "0.0.0.0"
    inference_port: int = 8000
    train_notify_url: str = "http://inference:8000/models/reload"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
