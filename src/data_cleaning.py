"""Clean and preprocess the UCI Wine Quality dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/winequality-red.csv")
OUTPUT_PATH = Path("data/processed/winequality_cleaned.csv")
TARGET = "quality"


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the wine quality dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path, sep=";")


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid values and duplicate records."""
    cleaned = dataframe.copy()

    if TARGET not in cleaned.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=[TARGET])
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.reset_index(drop=True)

    return cleaned


def preprocess_features(dataframe: pd.DataFrame) -> tuple:
    """Split data and preprocess features without data leakage."""
    features = dataframe.drop(columns=[TARGET])
    target = dataframe[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    x_train_scaled = pipeline.fit_transform(x_train)
    x_test_scaled = pipeline.transform(x_test)

    if not np.isfinite(x_train_scaled).all():
        raise ValueError("Training data contains invalid values.")

    if not np.isfinite(x_test_scaled).all():
        raise ValueError("Testing data contains invalid values.")

    return x_train_scaled, x_test_scaled, y_train, y_test


def main() -> None:
    """Execute the cleaning and preprocessing workflow."""
    dataframe = load_dataset()
    cleaned = clean_dataset(dataframe)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUTPUT_PATH, index=False)

    x_train, x_test, y_train, y_test = preprocess_features(cleaned)

    print(f"Original records: {len(dataframe)}")
    print(f"Cleaned records: {len(cleaned)}")
    print(f"Duplicates removed: {len(dataframe) - len(cleaned)}")
    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")
    print(f"Feature count: {x_train.shape[1]}")
    print(f"Cleaned dataset saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
