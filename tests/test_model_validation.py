import numpy as np

from src.model_validation import (
    create_model_pipeline,
    evaluate_kfold,
    evaluate_stratified_kfold,
    load_validation_data,
    split_dataset,
)


def test_load_validation_data():
    X, y = load_validation_data()

    assert X.shape == (1599, 11)
    assert len(y) == 1599
    assert y.name == "quality"


def test_stratified_split():
    X, y = load_validation_data()

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    assert len(X_train) == 1279
    assert len(X_test) == 320
    assert set(y_train.unique()) == set(y.unique())
    assert set(y_test.unique()) == set(y.unique())


def test_unstratified_split():
    X, y = load_validation_data()

    X_train, X_test, _, _ = split_dataset(X, y, stratify=False)

    assert len(X_train) == 1279
    assert len(X_test) == 320


def test_model_pipeline():
    model = create_model_pipeline()

    assert "scaler" in model.named_steps
    assert "classifier" in model.named_steps


def test_kfold_evaluation():
    X, y = load_validation_data()
    results = evaluate_kfold(X, y)

    assert len(results["test_accuracy"]) == 5
    assert np.all(np.isfinite(results["test_accuracy"]))


def test_stratified_kfold_evaluation():
    X, y = load_validation_data()
    results = evaluate_stratified_kfold(X, y)

    assert len(results["test_accuracy"]) == 5
    assert np.all(np.isfinite(results["test_accuracy"]))
