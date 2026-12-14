"""Inspect the UCI Wine Quality dataset."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path("data/winequality-red.csv")


def inspect_dataset(dataframe: pd.DataFrame) -> None:
    """Display dataset structure, quality and statistical information."""

    print("\n--- Dataset Shape ---")
    print(dataframe.shape)

    print("\n--- Data Types ---")
    print(dataframe.dtypes)

    print("\n--- Missing Values ---")
    print(dataframe.isnull().sum())

    print("\n--- Duplicate Records ---")
    print(dataframe.duplicated().sum())

    print("\n--- Statistical Summary ---")
    print(dataframe.describe())

    numeric_data = dataframe.select_dtypes(include=np.number)

    print("\n--- Infinite Values ---")
    print(np.isinf(numeric_data).sum())


def main() -> None:
    """Load and inspect the wine quality dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    dataframe = pd.read_csv(DATA_PATH, sep=";")

    print("--- First Five Records ---")
    print(dataframe.head())

    inspect_dataset(dataframe)


if __name__ == "__main__":
    main()
