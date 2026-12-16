"""Handle imbalanced classification data using SMOTE."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from src.feature_scaling import load_features

OUTPUT_DIR = Path("results/smote")


def apply_smote(X, y, k_neighbors=5, random_state=42):
    """Balance minority classes by generating synthetic samples."""

    if not isinstance(k_neighbors, int) or isinstance(k_neighbors, bool):
        raise ValueError("k_neighbors must be a positive integer.")

    if k_neighbors < 1:
        raise ValueError("k_neighbors must be a positive integer.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of samples.")

    if len(X) == 0:
        raise ValueError("X and y cannot be empty.")

    if isinstance(X, pd.DataFrame):
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
            raise ValueError("All features must be numeric.")

        if X.isnull().any().any():
            raise ValueError("X cannot contain missing values.")

        columns = X.columns
        index = X.index
        X_array = X.to_numpy(dtype=float)
    else:
        X_array = np.asarray(X, dtype=float)
        columns = None
        index = None

    y_array = np.asarray(y)

    if X_array.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if y_array.ndim != 1:
        raise ValueError("y must be one-dimensional.")

    if not np.isfinite(X_array).all():
        raise ValueError("X must contain only finite values.")

    if pd.isna(y_array).any():
        raise ValueError("y cannot contain missing values.")

    class_counts = Counter(y_array)
    majority_count = max(class_counts.values())

    rng = np.random.default_rng(random_state)

    synthetic_features = []
    synthetic_labels = []

    for class_label, count in class_counts.items():
        if count == majority_count:
            continue

        if count <= k_neighbors:
            raise ValueError(
                f"Class {class_label} has {count} samples. "
                f"At least {k_neighbors + 1} are required."
            )

        class_samples = X_array[y_array == class_label]

        neighbors_model = NearestNeighbors(n_neighbors=k_neighbors + 1)
        neighbors_model.fit(class_samples)

        neighbors = neighbors_model.kneighbors(
            class_samples,
            return_distance=False,
        )

        samples_needed = majority_count - count

        for _ in range(samples_needed):
            sample_index = rng.integers(0, count)
            neighbor_index = rng.choice(neighbors[sample_index, 1:])

            sample = class_samples[sample_index]
            neighbor = class_samples[neighbor_index]

            interpolation = rng.random()

            synthetic_sample = sample + interpolation * (neighbor - sample)

            synthetic_features.append(synthetic_sample)
            synthetic_labels.append(class_label)

    X_synthetic = np.asarray(synthetic_features)
    y_synthetic = np.asarray(synthetic_labels)

    X_resampled = np.vstack([X_array, X_synthetic])
    y_resampled = np.concatenate([y_array, y_synthetic])

    if columns is not None:
        X_resampled = pd.DataFrame(
            X_resampled,
            columns=columns,
        )

    y_resampled = pd.Series(y_resampled, name=getattr(y, "name", None))

    return X_resampled, y_resampled


def prepare_smote_data(test_size=0.2, random_state=42, k_neighbors=5):
    """Split, scale and resample training data without data leakage."""

    X, y = load_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    X_resampled, y_resampled = apply_smote(
        X_train_scaled,
        y_train,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "X_resampled": X_resampled,
        "y_resampled": y_resampled,
        "scaler": scaler,
    }


def save_class_distribution(y_before, y_after):
    """Save class distributions before and after SMOTE."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    before = y_before.value_counts().sort_index()
    after = y_after.value_counts().sort_index()

    distribution = pd.DataFrame(
        {
            "quality": before.index,
            "before_smote": before.values,
            "after_smote": after.reindex(before.index).values,
        }
    )

    csv_path = OUTPUT_DIR / "class_distribution.csv"
    distribution.to_csv(csv_path, index=False)

    ax = distribution.set_index("quality").plot(
        kind="bar",
        figsize=(10, 6),
    )

    ax.set_xlabel("Wine Quality")
    ax.set_ylabel("Number of Samples")
    ax.set_title("Class Distribution Before and After SMOTE")
    ax.legend(["Before SMOTE", "After SMOTE"])
    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()

    plot_path = OUTPUT_DIR / "class_distribution.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return csv_path, plot_path


def main():
    """Run the complete SMOTE workflow and save evidence."""

    result = prepare_smote_data()

    csv_path, plot_path = save_class_distribution(
        result["y_train"],
        result["y_resampled"],
    )

    print("\n=== SMOTE: Class Distribution ===")
    print("Before SMOTE:")
    print(result["y_train"].value_counts().sort_index())

    print("\nAfter SMOTE:")
    print(result["y_resampled"].value_counts().sort_index())

    print("\nDataset shapes:")
    print("Original training:", result["X_train"].shape)
    print("Resampled training:", result["X_resampled"].shape)
    print("Test:", result["X_test"].shape)

    print("\nSaved evidence:")
    print(csv_path.resolve())
    print(plot_path.resolve())


if __name__ == "__main__":
    main()
