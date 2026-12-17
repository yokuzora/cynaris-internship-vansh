from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src.smote import apply_smote, prepare_smote_data


def test_smote_balances_all_classes():
    X = pd.DataFrame({"feature": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]})
    y = pd.Series([0] * 8 + [1] * 4)

    X_resampled, y_resampled = apply_smote(X, y, k_neighbors=2, random_state=42)

    counts = Counter(y_resampled)

    assert counts[0] == counts[1] == 8
    assert len(X_resampled) == 16


def test_smote_preserves_feature_columns():
    X = pd.DataFrame({"first": range(12), "second": range(12, 24)})
    y = pd.Series([0] * 8 + [1] * 4)

    X_resampled, _ = apply_smote(X, y, k_neighbors=2)

    assert list(X_resampled.columns) == ["first", "second"]


def test_smote_is_reproducible():
    X = pd.DataFrame({"feature": range(12)})
    y = pd.Series([0] * 8 + [1] * 4)

    first_X, first_y = apply_smote(X, y, k_neighbors=2, random_state=42)
    second_X, second_y = apply_smote(X, y, k_neighbors=2, random_state=42)

    pd.testing.assert_frame_equal(first_X, second_X)
    pd.testing.assert_series_equal(first_y, second_y)


def test_smote_does_not_modify_original_data():
    X = pd.DataFrame({"feature": range(12)})
    y = pd.Series([0] * 8 + [1] * 4)

    original_X = X.copy()
    original_y = y.copy()

    apply_smote(X, y, k_neighbors=2)

    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_series_equal(y, original_y)


def test_smote_rejects_too_small_minority_class():
    X = pd.DataFrame({"feature": range(8)})
    y = pd.Series([0] * 6 + [1] * 2)

    with pytest.raises(ValueError, match="At least"):
        apply_smote(X, y, k_neighbors=2)


def test_smote_rejects_invalid_neighbor_count():
    X = pd.DataFrame({"feature": range(8)})
    y = pd.Series([0] * 6 + [1] * 2)

    with pytest.raises(ValueError, match="positive integer"):
        apply_smote(X, y, k_neighbors=0)


def test_smote_rejects_mismatched_lengths():
    X = pd.DataFrame({"feature": range(5)})
    y = pd.Series([0, 0, 0])

    with pytest.raises(ValueError, match="same number"):
        apply_smote(X, y)


def test_prepare_smote_data_keeps_test_set_unchanged():
    result = prepare_smote_data()

    assert len(result["X_test"]) == 320
    assert len(result["y_test"]) == 320
    assert len(result["X_resampled"]) > len(result["X_train"])

    assert result["X_test"].shape[1] == 11
    assert np.isfinite(result["X_resampled"].to_numpy()).all()


def test_prepare_smote_data_preserves_all_classes():
    result = prepare_smote_data()

    original_classes = set(result["y_train"])
    resampled_classes = set(result["y_resampled"])

    assert original_classes == resampled_classes

    counts = Counter(result["y_resampled"])

    assert len(set(counts.values())) == 1
