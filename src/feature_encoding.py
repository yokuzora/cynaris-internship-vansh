"""Demonstrate categorical encoding techniques."""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder


def create_sample_dataset() -> pd.DataFrame:
    """Create a small dataset containing nominal and ordinal categories."""
    return pd.DataFrame(
        {
            "city": [
                "Bengaluru",
                "Chennai",
                "Delhi",
                "Mumbai",
                "Bengaluru",
                "Chennai",
            ],
            "education": [
                "Bachelor's",
                "Master's",
                "School",
                "PhD",
                "Master's",
                "Bachelor's",
            ],
            "device": [
                "Mobile",
                "Desktop",
                "Tablet",
                "Mobile",
                "Tablet",
                "Desktop",
            ],
            "purchased": ["Yes", "No", "Yes", "Yes", "No", "No"],
        }
    )


def encode_target(data: pd.DataFrame) -> pd.Series:
    """Encode binary target labels using LabelEncoder."""
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(data["purchased"])

    return pd.Series(encoded, name="purchased_encoded")


def encode_nominal_features(data: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode nominal input features."""
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    encoded = encoder.fit_transform(data[["city", "device"]])

    return pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(["city", "device"]),
        index=data.index,
    )


def encode_ordinal_features(data: pd.DataFrame) -> pd.DataFrame:
    """Ordinal encode education according to its natural order."""
    categories = [["School", "Bachelor's", "Master's", "PhD"]]

    encoder = OrdinalEncoder(categories=categories)

    encoded = encoder.fit_transform(data[["education"]])

    return pd.DataFrame(
        encoded.astype(int),
        columns=["education_encoded"],
        index=data.index,
    )


def main() -> None:
    data = create_sample_dataset()

    print("\nOriginal dataset:")
    print(data)

    print("\nLabel encoded target:")
    print(encode_target(data))

    print("\nOne-hot encoded nominal features:")
    print(encode_nominal_features(data))

    print("\nOrdinal encoded education:")
    print(encode_ordinal_features(data))


if __name__ == "__main__":
    main()
