from category_encoders import CatBoostEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.common.features import (
    CATEGORICAL_CATBOOST_ENCODED,
    CATEGORICAL_ORDINAL_ENCODED,
    NUMERICAL_FEATURES,
    ORDINAL_MAPPING,
)


def build_preprocessor() -> ColumnTransformer:
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale_numerical", StandardScaler(), NUMERICAL_FEATURES),
            (
                "ordinal_categorical",
                OrdinalEncoder(
                    cols=CATEGORICAL_ORDINAL_ENCODED,
                    mapping=ORDINAL_MAPPING,
                    handle_unknown="value",
                    handle_missing="value",
                ),
                CATEGORICAL_ORDINAL_ENCODED,
            ),
            (
                "catboost_categorical",
                CatBoostEncoder(
                    cols=CATEGORICAL_CATBOOST_ENCODED,
                    sigma=None,
                    a=1.0,
                    handle_unknown="value",
                    handle_missing="value",
                    random_state=42,
                ),
                CATEGORICAL_CATBOOST_ENCODED,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor
