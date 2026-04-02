from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.common.features import IDENTIFIER_COLUMN, TARGET_COLUMN


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    prepared = dataframe.copy()
    if IDENTIFIER_COLUMN in prepared.columns:
        prepared = prepared.drop(columns=[IDENTIFIER_COLUMN])

    prepared["TotalCharges"] = pd.to_numeric(prepared["TotalCharges"], errors="coerce")
    prepared["TotalCharges"] = prepared["TotalCharges"].fillna(0.0)
    prepared["TotalChargesLog"] = np.log1p(prepared["TotalCharges"])

    bins = [-np.inf, 12, 60, np.inf]
    labels = [0, 1, 2]
    prepared["tenure_bins"] = pd.cut(
        prepared["tenure"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    ).astype(int)
    prepared["SeniorCitizen"] = prepared["SeniorCitizen"].astype(str)
    return prepared


def prepare_training_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    prepared = prepare_features(dataframe)
    if TARGET_COLUMN in prepared.columns:
        prepared[TARGET_COLUMN] = np.where(prepared[TARGET_COLUMN] == "Yes", 1, 0)
    return prepared


def split_features_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = dataframe.drop(columns=[TARGET_COLUMN])
    target = dataframe[TARGET_COLUMN]
    return features, target


def records_to_dataframe(records: Iterable[dict]) -> pd.DataFrame:
    return prepare_features(pd.DataFrame(records))
