"""Feature engineering for the Wine Quality dataset."""

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "free sulfur dioxide",
    "total sulfur dioxide",
    "alcohol",
]


def engineer_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features from the Wine Quality dataset.

    Adds a sulphur dioxide ratio and an alcohol category.
    Preserves the original columns and does not modify the input.
    """
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns required for feature engineering: {missing_columns}"
        )

    engineered = dataframe.copy()

    # Feature 1: Relative proportion of free sulphur dioxide.
    total_so2 = engineered["total sulfur dioxide"].replace(0, np.nan)

    engineered["free_so2_ratio"] = (
        engineered["free sulfur dioxide"] / total_so2
    )

    # Feature 2: Coarse alcohol categories.
    engineered["alcohol_band"] = pd.cut(
        engineered["alcohol"],
        bins=[-np.inf, 10.0, 12.0, np.inf],
        labels=["low", "medium", "high"],
    )

    return engineered