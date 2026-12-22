
"""Integration tests for the end-to-end preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from preprocessing.pipeline import load_dataset, preprocess


def test_load_dataset():
    dataframe = load_dataset()

    assert dataframe.shape == (1599, 12)
    assert "quality" in dataframe.columns


def test_preprocess_returns_expected_structure():
    result = preprocess(load_dataset())

    expected_keys = {
        "X_train",
        "X_test",
        "y_train",
        "y_test",
        "X_train_resampled",
        "y_train_resampled",
        "preprocessor",
        "cleaned_data",
    }

    assert set(result.keys()) == expected_keys


def test_preprocess_returns_correct_shapes():
    result = preprocess(load_dataset())

    assert result["X_train"].shape == (1087, 12)
    assert result["X_test"].shape == (272, 12)


def test_preprocessing_removes_duplicates():
    result = preprocess(load_dataset())

    assert not result["cleaned_data"].duplicated().any()


def test_train_test_indices_do_not_overlap():
    result = preprocess(load_dataset())

    train_indices = set(result["X_train"].index)
    test_indices = set(result["X_test"].index)

    assert train_indices.isdisjoint(test_indices)
    assert len(train_indices | test_indices) == 1359


def test_processed_data_has_no_invalid_values():
    result = preprocess(load_dataset())

    assert np.isfinite(result["X_train"].to_numpy()).all()
    assert np.isfinite(result["X_test"].to_numpy()).all()


def test_target_is_not_in_feature_columns():
    result = preprocess(load_dataset())

    assert "quality" not in result["X_train"].columns
    assert "quality" not in result["X_test"].columns


def test_original_dataframe_is_not_modified():
    dataframe = load_dataset()
    original = dataframe.copy()

    preprocess(dataframe)

    pd.testing.assert_frame_equal(dataframe, original)


def test_invalid_test_size_is_rejected():
    with pytest.raises(ValueError, match="test_size"):
        preprocess(load_dataset(), test_size=1.0)


def test_missing_target_is_rejected():
    dataframe = load_dataset().drop(columns=["quality"])

    with pytest.raises(ValueError, match="quality"):
        preprocess(dataframe)


def test_smote_balances_training_classes():
    result = preprocess(load_dataset())

    class_counts = result["y_train_resampled"].value_counts()

    assert class_counts.nunique() == 1


def test_smote_does_not_change_test_set():
    result = preprocess(load_dataset())

    assert len(result["X_test"]) == 272
    assert len(result["y_test"]) == 272
    assert len(result["X_train_resampled"]) > len(result["X_train"])
