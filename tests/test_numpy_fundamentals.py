
import numpy as np

from src.numpy_fundamentals import DATASET_PATH


def test_array_dimensions() -> None:
    array_1d = np.array([10, 20, 30, 40])
    array_2d = np.array([[1, 2, 3], [4, 5, 6]])
    array_3d = np.zeros((3, 2, 2))

    assert array_1d.shape == (4,)
    assert array_2d.shape == (2, 3)
    assert array_3d.shape == (3, 2, 2)


def test_broadcasting() -> None:
    prices = np.array([100, 200, 300])

    result = prices + 10

    np.testing.assert_array_equal(
        result,
        np.array([110, 210, 310]),
    )


def test_vectorisation() -> None:
    numbers = np.array([1, 2, 3, 4, 5])

    result = numbers ** 2

    np.testing.assert_array_equal(
        result,
        np.array([1, 4, 9, 16, 25]),
    )


def test_matrix_multiplication() -> None:
    matrix_a = np.array([[1, 2], [3, 4]])
    matrix_b = np.array([[5, 6], [7, 8]])

    result = np.matmul(matrix_a, matrix_b)

    expected = np.array([[19, 22], [43, 50]])

    np.testing.assert_array_equal(result, expected)


def test_dataset_exists() -> None:
    assert DATASET_PATH.exists()
