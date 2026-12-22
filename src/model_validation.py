"""Evaluate train/test splitting and cross-validation strategies."""

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/winequality-red.csv")
TARGET = "quality"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5


def load_validation_data(path: Path = DATA_PATH):
    """Load Wine Quality data and separate features from target."""
    dataframe = pd.read_csv(path, sep=";")

    X = dataframe.drop(columns=[TARGET])
    y = dataframe[TARGET]

    return X, y


def split_dataset(X, y, stratify=True):
    """Split data into training and testing sets.

    Stratification preserves the approximate class distribution
    in both sets when enabled.
    """
    stratification_target = y if stratify else None

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratification_target,
    )


def create_model_pipeline():
    """Create a preprocessing and classification pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def evaluate_kfold(X, y):
    """Evaluate the model using ordinary K-Fold cross-validation."""
    model = create_model_pipeline()

    kfold = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    return cross_validate(
        model,
        X,
        y,
        cv=kfold,
        scoring=["accuracy", "balanced_accuracy"],
        return_train_score=True,
    )


def evaluate_stratified_kfold(X, y):
    """Evaluate the model using Stratified K-Fold cross-validation."""
    model = create_model_pipeline()

    stratified_kfold = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    return cross_validate(
        model,
        X,
        y,
        cv=stratified_kfold,
        scoring=["accuracy", "balanced_accuracy"],
        return_train_score=True,
    )


def compare_cross_validation(X, y):
    """Compare ordinary and stratified K-Fold validation results."""
    results = {
        "KFold": evaluate_kfold(X, y),
        "StratifiedKFold": evaluate_stratified_kfold(X, y),
    }

    for method, scores in results.items():
        print(f"\n{'=' * 15} {method} {'=' * 15}")

        for metric in ["test_accuracy", "test_balanced_accuracy"]:
            values = scores[metric]

            print(f"\n{metric}:")
            print("Fold scores:", values.round(4))
            print(f"Mean: {values.mean():.4f}")
            print(f"Standard deviation: {values.std():.4f}")

    return results


def main():
    X, y = load_validation_data()

    # Compare unstratified and stratified train/test splits
    for stratify in [False, True]:
        X_train, X_test, y_train, y_test = split_dataset(X, y, stratify=stratify)

        split_name = "Stratified" if stratify else "Unstratified"

        print(f"\n{'=' * 15} {split_name} Split {'=' * 15}")
        print("Training shape:", X_train.shape)
        print("Testing shape:", X_test.shape)

        print("\nTraining distribution:")
        print(y_train.value_counts(normalize=True).sort_index().round(3))

        print("\nTesting distribution:")
        print(y_test.value_counts(normalize=True).sort_index().round(3))

        # Retain the stratified training data for cross-validation
        if stratify:
            X_train_stratified = X_train
            y_train_stratified = y_train

    # Cross-validation uses training data only.
    # The holdout test set remains untouched.
    print("\n\nCROSS-VALIDATION COMPARISON (TRAINING SET ONLY)")
    compare_cross_validation(X_train_stratified, y_train_stratified)


if __name__ == "__main__":
    main()
