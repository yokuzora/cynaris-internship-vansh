import numpy as np
import pandas as pd

from src.feature_scaling import (
    load_features,
    split_features,
    apply_scaling,
)


def test_load_features():
    X, y = load_features()

    assert X.shape == (1599, 11)
    assert len(y) == 1599
    assert "quality" not in X.columns


def test_train_test_split():
    X, y = load_features()

    X_train, X_test, y_train, y_test = split_features(X, y)

    assert len(X_train) == 1279
    assert len(X_test) == 320
    assert len(y_train) == 1279
    assert len(y_test) == 320


def test_all_scalers_are_applied():
    X, y = load_features()
    X_train, X_test, _, _ = split_features(X, y)

    results = apply_scaling(X_train, X_test)

    assert set(results.keys()) == {
        "standard",
        "minmax",
        "robust",
        "normalizer",
    }


def test_scaled_data_has_correct_shape():
    X, y = load_features()
    X_train, X_test, _, _ = split_features(X, y)

    results = apply_scaling(X_train, X_test)

    for result in results.values():
        assert result["X_train"].shape == X_train.shape
        assert result["X_test"].shape == X_test.shape


def test_scaled_data_contains_finite_values():
    X, y = load_features()
    X_train, X_test, _, _ = split_features(X, y)

    results = apply_scaling(X_train, X_test)

    for result in results.values():
        assert np.isfinite(result["X_train"].to_numpy()).all()
        assert np.isfinite(result["X_test"].to_numpy()).all()


def test_standard_scaler_training_statistics():
    X, y = load_features()
    X_train, X_test, _, _ = split_features(X, y)

    results = apply_scaling(X_train, X_test)
    scaled = results["standard"]["X_train"]

    assert np.allclose(scaled.mean().values, 0, atol=1e-10)
    assert np.allclose(scaled.std(ddof=0).values, 1, atol=1e-10)


def test_minmax_scaler_training_range():
    X, y = load_features()
    X_train, X_test, _, _ = split_features(X, y)

    results = apply_scaling(X_train, X_test)
    scaled = results["minmax"]["X_train"]

    assert np.allclose(scaled.min().values, 0)
    assert np.allclose(scaled.max().values, 1)


def test_normalizer_produces_unit_norm_rows():
    X, y = load_features()
    X_train, X_test, _, _ = split_features(X, y)

    results = apply_scaling(X_train, X_test)

    normalized = results["normalizer"]["X_train"]

    row_norms = np.linalg.norm(normalized.to_numpy(), axis=1)

    assert np.allclose(row_norms, 1.0)
