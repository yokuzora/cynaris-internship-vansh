import numpy as np
import pandas as pd
import pytest

from src.data_cleaning import clean_dataset, preprocess_features


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "alcohol": [
                9.4,
                10.0,
                11.0,
                9.4,
                12.0,
                10.5,
                9.8,
                10.2,
                11.5,
                9.6,
                12.2,
                10.8,
                9.7,
                10.4,
                11.2,
                9.9,
                12.5,
                10.6,
                9.5,
                10.1,
            ],
            "acidity": [
                7.4,
                7.8,
                8.0,
                7.4,
                6.5,
                7.0,
                7.2,
                7.6,
                8.1,
                7.3,
                6.7,
                7.1,
                7.5,
                7.9,
                8.2,
                7.7,
                6.8,
                7.2,
                7.6,
                7.8,
            ],
            "quality": [
                5,
                6,
                6,
                5,
                7,
                5,
                5,
                6,
                6,
                5,
                7,
                5,
                5,
                6,
                6,
                5,
                7,
                5,
                5,
                6,
            ],
        }
    )


def test_clean_dataset_removes_duplicates(sample_data):
    cleaned = clean_dataset(sample_data)

    assert len(cleaned) == 19
    assert not cleaned.duplicated().any()


def test_clean_dataset_removes_infinite_values(sample_data):
    sample_data.loc[0, "alcohol"] = np.inf

    cleaned = clean_dataset(sample_data)

    assert not np.isinf(cleaned.select_dtypes(include=np.number)).any().any()


def test_clean_dataset_removes_missing_targets(sample_data):
    sample_data.loc[0, "quality"] = np.nan

    cleaned = clean_dataset(sample_data)

    assert cleaned["quality"].notna().all()


def test_clean_dataset_requires_target(sample_data):
    sample_data = sample_data.drop(columns=["quality"])

    with pytest.raises(ValueError):
        clean_dataset(sample_data)


def test_preprocessing_returns_expected_shapes(sample_data):
    cleaned = clean_dataset(sample_data)

    x_train, x_test, y_train, y_test = preprocess_features(cleaned)

    assert x_train.shape[1] == 2
    assert x_test.shape[1] == 2
    assert len(x_train) + len(x_test) == len(cleaned)
    assert len(y_train) == len(x_train)
    assert len(y_test) == len(x_test)


def test_preprocessing_handles_missing_features(sample_data):
    sample_data.loc[0, "alcohol"] = np.nan
    cleaned = clean_dataset(sample_data)

    x_train, x_test, _, _ = preprocess_features(cleaned)

    assert np.isfinite(x_train).all()
    assert np.isfinite(x_test).all()
