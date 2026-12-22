"""Apply and compare feature scaling techniques."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    MinMaxScaler,
    Normalizer,
    RobustScaler,
    StandardScaler,
)

DATA_PATH = Path("data/winequality-red.csv")
OUTPUT_DIR = Path("results/feature_engineering/scaling")
TARGET = "quality"

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "normalizer": Normalizer,
}


def load_features(path: Path = DATA_PATH):
    """Load Wine Quality data and separate features from target."""
    dataframe = pd.read_csv(path, sep=";")

    features = dataframe.drop(columns=[TARGET])
    target = dataframe[TARGET]

    return features, target


def split_features(features, target, random_state=42):
    """Split data before fitting transformations."""
    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=random_state,
    )


def apply_scaling(X_train, X_test):
    """Fit each scaler on training data and transform both sets."""
    results = {}

    for name, scaler_class in SCALERS.items():
        scaler = scaler_class()

        train_scaled = scaler.fit_transform(X_train)
        test_scaled = scaler.transform(X_test)

        results[name] = {
            "scaler": scaler,
            "X_train": pd.DataFrame(
                train_scaled,
                columns=X_train.columns,
                index=X_train.index,
            ),
            "X_test": pd.DataFrame(
                test_scaled,
                columns=X_test.columns,
                index=X_test.index,
            ),
        }

    return results


def plot_scaling_comparison(X_train, results):
    """Plot original and transformed feature distributions."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_features = [
        "alcohol",
        "residual sugar",
        "total sulfur dioxide",
        "density",
    ]

    for feature in selected_features:
        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        X_train[feature].hist(ax=axes[0], bins=25)
        axes[0].set_title("Original")

        for axis, scaler_name in zip(
            axes[1:],
            ["standard", "minmax", "robust", "normalizer"],
        ):
            results[scaler_name]["X_train"][feature].hist(
                ax=axis,
                bins=25,
            )
            axis.set_title(scaler_name.capitalize())

        fig.suptitle(f"Scaling comparison: {feature}")
        fig.tight_layout()

        output_path = OUTPUT_DIR / f"{feature.replace(' ', '_')}_scaling.png"
        fig.savefig(output_path, dpi=150)
        plt.close(fig)


def main():
    X, y = load_features()

    X_train, X_test, y_train, y_test = split_features(X, y)

    results = apply_scaling(X_train, X_test)

    print("Original training shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    print("\nScaling summary:")

    for name, result in results.items():
        print(f"\n{name.upper()}")
        print(result["X_train"].describe().loc[["mean", "std", "min", "max"]])

    plot_scaling_comparison(X_train, results)

    print(f"\nPlots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
