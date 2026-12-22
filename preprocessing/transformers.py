"""Reusable preprocessing transformers for the Wine Quality dataset."""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Build a fitted-later transformation architecture for input features."""

    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")

    if features.empty or features.shape[1] == 0:
        raise ValueError("features cannot be empty.")

    numeric_columns = features.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = features.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    if not numeric_columns and not categorical_columns:
        raise ValueError("No supported numeric or categorical features found.")

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def fit_transform_features(
    features: pd.DataFrame,
) -> tuple[pd.DataFrame, ColumnTransformer]:
    """Fit transformations on training data and return transformed features."""

    preprocessor = build_preprocessor(features)

    transformed = preprocessor.fit_transform(features)

    transformed_features = pd.DataFrame(
        transformed,
        columns=preprocessor.get_feature_names_out(),
        index=features.index,
    )

    return transformed_features, preprocessor


def transform_features(
    features: pd.DataFrame,
    preprocessor: ColumnTransformer,
) -> pd.DataFrame:
    """Transform new data using an already fitted preprocessor."""

    transformed = preprocessor.transform(features)

    return pd.DataFrame(
        transformed,
        columns=preprocessor.get_feature_names_out(),
        index=features.index,
    )