import pandas as pd

from src.common.dataset import prepare_training_dataframe


def test_prepare_training_dataframe_creates_expected_features(sample_record):
    dataframe = pd.DataFrame([sample_record])
    result = prepare_training_dataframe(dataframe)

    assert "customerID" not in result.columns
    assert result.loc[0, "TotalCharges"] == 100.1
    assert result.loc[0, "TotalChargesLog"] > 0
    assert result.loc[0, "tenure_bins"] == 1
    assert result.loc[0, "Churn"] == 0
