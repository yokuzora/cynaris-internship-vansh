
from pathlib import Path

import pandas as pd

# Locate the dataset relative to the project root.
DATASET_PATH = Path("data") / "winequality-red.csv"


def inspect_dataset() -> None:
    """Load and inspect the Wine Quality dataset."""
    df = pd.read_csv(DATASET_PATH, sep=";")

    print("\n--- First Five Records ---")
    print(df.head())

    print("\n--- Dataset Shape ---")
    print(df.shape)

    print("\n--- Column Names ---")
    print(df.columns.tolist())

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Missing Values ---")
    print(df.isnull().sum())


if __name__ == "__main__":
    inspect_dataset()
