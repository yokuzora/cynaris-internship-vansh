"""End-to-end preprocessing pipeline for the Wine Quality dataset."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing.features import engineer_features
from preprocessing.transformers import (
    fit_transform_features,
    transform_features,
)
from src.data_cleaning import clean_dataset
from src.smote import apply_smote


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "winequality-red.csv"
CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned_dataset.csv"

PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.joblib"

PREPARED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "prepared_data.joblib"
)

TARGET = "quality"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Wine Quality dataset from the specified CSV file."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path, sep=";")


def preprocess(
    dataframe: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Clean, engineer, split, transform and resample the dataset.

    Fit preprocessing transformations on training data only.
    Apply SMOTE exclusively to the transformed training data.
    Keep the original test data untouched.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    # 1. Clean the dataset.
    cleaned = clean_dataset(dataframe)

    # 2. Engineer features.
    engineered = engineer_features(cleaned)

    # 3. Separate features and target.
    # Exclude alcohol_band because SMOTE interpolates numerical features.
    X = engineered.drop(columns=[TARGET, "alcohol_band"])
    y = engineered[TARGET]

    # 4. Stratified train-test split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # 5. Fit preprocessing transformations on training data only.
    X_train_processed, preprocessor = fit_transform_features(X_train)

    # 6. Transform test data using the fitted preprocessor.
    X_test_processed = transform_features(
        X_test,
        preprocessor,
    )

    # 7. Apply SMOTE only to training data.
    X_train_resampled, y_train_resampled = apply_smote(
        X_train_processed,
        y_train,
        k_neighbors=5,
        random_state=random_state,
    )

    # 8. Validate processed data.
    if not np.isfinite(X_train_processed.to_numpy()).all():
        raise ValueError("Processed training data contains invalid values.")

    if not np.isfinite(X_test_processed.to_numpy()).all():
        raise ValueError("Processed test data contains invalid values.")

    if not np.isfinite(X_train_resampled.to_numpy()).all():
        raise ValueError("Resampled training data contains invalid values.")

    # 9. Return all datasets and fitted objects.
    return {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_resampled": X_train_resampled,
        "y_train_resampled": y_train_resampled,
        "preprocessor": preprocessor,
        "cleaned_data": cleaned,
    }


def main() -> None:
    """Execute preprocessing and save reusable artifacts."""

    dataframe = load_dataset()

    result = preprocess(
        dataframe,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # Create artifact directories.
    CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREPARED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save cleaned dataset.
    result["cleaned_data"].to_csv(
        CLEANED_PATH,
        index=False,
    )

    # Save fitted preprocessing transformer.
    joblib.dump(
        result["preprocessor"],
        PREPROCESSOR_PATH,
    )

    # Save original and resampled datasets.
    prepared_data = {
        "X_train": result["X_train"],
        "X_test": result["X_test"],
        "y_train": result["y_train"],
        "y_test": result["y_test"],
        "X_train_resampled": result["X_train_resampled"],
        "y_train_resampled": result["y_train_resampled"],
        "feature_names": result["X_train"].columns.tolist(),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    joblib.dump(
        prepared_data,
        PREPARED_DATA_PATH,
    )

    # Display execution summary.
    print("\n=== End-to-End Preprocessing Pipeline ===")

    print("\nDataset records:")
    print("Original:", len(dataframe))
    print("Cleaned:", len(result["cleaned_data"]))

    print("\nDataset shapes:")
    print("Original training:", result["X_train"].shape)
    print("Resampled training:", result["X_train_resampled"].shape)
    print("Testing:", result["X_test"].shape)

    print("\nTraining distribution before SMOTE:")
    print(result["y_train"].value_counts().sort_index())

    print("\nTraining distribution after SMOTE:")
    print(result["y_train_resampled"].value_counts().sort_index())

    print("\nTesting distribution:")
    print(result["y_test"].value_counts().sort_index())

    print("\nMissing values:")
    print("Training:", result["X_train"].isna().sum().sum())
    print("Testing:", result["X_test"].isna().sum())

    print("\nSaved artifacts:")
    print(CLEANED_PATH)
    print(PREPROCESSOR_PATH)
    print(PREPARED_DATA_PATH)


if __name__ == "__main__":
    main()
