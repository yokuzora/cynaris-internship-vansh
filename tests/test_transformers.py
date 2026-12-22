import numpy as np
import pandas as pd
import pytest

from preprocessing.transformers import (
    build_preprocessor,
    fit_transform_features,
    transform_features,
)


@pytest.fixture
def training_data():
    return pd.DataFrame({
        "alcohol": [9.0, 10.5, 12.0, 13.0, np.nan],
        "sulphates": [0.5, 0.6, 0.7, 0.8, 0.9],
        "alcohol_band": ["low", "medium", "medium", "high", None],
    })


def test_build_preprocessor(training_data):
    preprocessor = build_preprocessor(training_data)

    assert preprocessor is not None
    assert len(preprocessor.transformers) == 2


def test_fit_transform_removes_missing_values(training_data):
    transformed, _ = fit_transform_features(training_data)

    assert not transformed.isna().any().any()
    assert np.isfinite(transformed.to_numpy()).all()


def test_transform_preserves_feature_names(training_data):
    train, preprocessor = fit_transform_features(training_data)

    test = training_data.iloc[:2].copy()
    transformed_test = transform_features(test, preprocessor)

    assert list(train.columns) == list(transformed_test.columns)


def test_unknown_categories_are_supported(training_data):
    _, preprocessor = fit_transform_features(training_data)

    new_data = pd.DataFrame({
        "alcohol": [11.0],
        "sulphates": [0.65],
        "alcohol_band": ["premium"],
    })

    transformed = transform_features(new_data, preprocessor)

    assert transformed.shape[1] == 5
    assert np.isfinite(transformed.to_numpy()).all()


def test_scaler_is_fitted_only_on_training_data(training_data):
    train = training_data.iloc[:4].copy()

    _, preprocessor = fit_transform_features(train)

    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    scaler = numeric_pipeline.named_steps["scaler"]

    expected_means = train[["alcohol", "sulphates"]].mean()

    np.testing.assert_allclose(
        scaler.mean_,
        expected_means.to_numpy(),
    )

    # An extreme test observation must not affect fitted statistics.
    test = pd.DataFrame({
        "alcohol": [1000.0],
        "sulphates": [1000.0],
        "alcohol_band": ["high"],
    })

    transform_features(test, preprocessor)

    np.testing.assert_allclose(
        scaler.mean_,
        expected_means.to_numpy(),
    )


def test_original_training_data_is_not_modified(training_data):
    original = training_data.copy()

    fit_transform_features(training_data)

    pd.testing.assert_frame_equal(training_data, original)


def test_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="cannot be empty"):
        build_preprocessor(pd.DataFrame())


def test_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        build_preprocessor([[1, 2], [3, 4]])