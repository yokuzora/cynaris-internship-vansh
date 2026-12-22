import numpy as np
import pandas as pd
import pytest

from preprocessing.features import engineer_features


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "free sulfur dioxide": [10.0, 20.0, 15.0, 5.0],
        "total sulfur dioxide": [20.0, 40.0, 30.0, 0.0],
        "alcohol": [9.5, 11.0, 12.0, 13.0],
        "quality": [5, 6, 7, 8],
    })


def test_creates_two_features(sample_data):
    result = engineer_features(sample_data)

    assert "free_so2_ratio" in result.columns
    assert "alcohol_band" in result.columns


def test_calculates_ratio_correctly(sample_data):
    result = engineer_features(sample_data)

    assert result.loc[0, "free_so2_ratio"] == pytest.approx(0.5)
    assert result.loc[1, "free_so2_ratio"] == pytest.approx(0.5)


def test_zero_denominator_produces_missing_value(sample_data):
    result = engineer_features(sample_data)

    assert pd.isna(result.loc[3, "free_so2_ratio"])


def test_assigns_alcohol_categories(sample_data):
    result = engineer_features(sample_data)

    assert result["alcohol_band"].astype(str).tolist() == [
        "low", "medium", "medium", "high"
    ]


def test_does_not_modify_original_dataframe(sample_data):
    original = sample_data.copy()

    engineer_features(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)


def test_rejects_missing_required_columns(sample_data):
    sample_data = sample_data.drop(columns=["alcohol"])

    with pytest.raises(ValueError, match="Missing columns"):
        engineer_features(sample_data)


def test_handles_missing_input_values(sample_data):
    sample_data.loc[0, "alcohol"] = np.nan

    result = engineer_features(sample_data)

    assert pd.isna(result.loc[0, "alcohol_band"])