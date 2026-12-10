"""NumPy fundamentals for the Cynaris AI/ML internship."""

from pathlib import Path

import numpy as np
import pandas as pd

DATASET_PATH = Path("data") / "winequality-red.csv"


def demonstrate_array_dimensions() -> None:
    """Create and inspect arrays of different dimensions."""

    array_1d = np.array([10, 20, 30, 40])

    array_2d = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
        ]
    )

    array_3d = np.array(
        [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
            [[9, 10], [11, 12]],
        ]
    )

    arrays = {
        "1D": array_1d,
        "2D": array_2d,
        "3D": array_3d,
    }

    print("\n--- Array Dimensions ---")

    for name, array in arrays.items():
        print(f"\n{name} Array:\n{array}")
        print("Shape:", array.shape)
        print("Dimensions:", array.ndim)
        print("Elements:", array.size)


def demonstrate_broadcasting() -> None:
    """Demonstrate scalar and array broadcasting."""

    prices = np.array([100, 200, 300])
    tax = 10

    final_prices = prices + tax

    print("\n--- Broadcasting ---")
    print("Original prices:", prices)
    print("Tax:", tax)
    print("Final prices:", final_prices)


def demonstrate_vectorisation() -> None:
    """Perform arithmetic on arrays without explicit loops."""

    numbers = np.array([1, 2, 3, 4, 5])

    squared = numbers**2
    doubled = numbers * 2
    shifted = numbers + 10

    print("\n--- Vectorised Operations ---")
    print("Original:", numbers)
    print("Squared:", squared)
    print("Doubled:", doubled)
    print("Shifted:", shifted)


def demonstrate_matrix_multiplication() -> None:
    """Perform matrix multiplication using NumPy."""

    matrix_a = np.array(
        [
            [1, 2],
            [3, 4],
        ]
    )

    matrix_b = np.array(
        [
            [5, 6],
            [7, 8],
        ]
    )

    result = np.matmul(matrix_a, matrix_b)

    print("\n--- Matrix Multiplication ---")
    print("Matrix A:\n", matrix_a)
    print("Matrix B:\n", matrix_b)
    print("Result:\n", result)


def analyse_dataset() -> None:
    """Calculate descriptive statistics using NumPy."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    dataframe = pd.read_csv(DATASET_PATH, sep=";")

    numerical_data = dataframe.select_dtypes(include=np.number)

    values = numerical_data.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Dataset contains missing or infinite values.")

    means = np.mean(values, axis=0)
    standard_deviations = np.std(values, axis=0)

    correlation_matrix = np.corrcoef(
        values,
        rowvar=False,
    )

    feature_names = numerical_data.columns

    print("\n--- Dataset Analysis ---")
    print("Dataset shape:", dataframe.shape)

    print("\nFeature Means:")
    print(pd.Series(means, index=feature_names))

    print("\nPopulation Standard Deviations:")
    print(pd.Series(standard_deviations, index=feature_names))

    print("\nCorrelation Matrix:")
    print(
        pd.DataFrame(
            correlation_matrix,
            index=feature_names,
            columns=feature_names,
        )
    )

    print("\nAlcohol vs Quality Correlation:")
    alcohol_index = feature_names.get_loc("alcohol")
    quality_index = feature_names.get_loc("quality")

    print(correlation_matrix[alcohol_index, quality_index])


def main() -> None:
    """Execute all NumPy demonstrations."""

    demonstrate_array_dimensions()
    demonstrate_broadcasting()
    demonstrate_vectorisation()
    demonstrate_matrix_multiplication()
    analyse_dataset()


if __name__ == "__main__":
    main()
