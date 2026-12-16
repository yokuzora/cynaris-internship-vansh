"""Tests for feature selection."""

import numpy as np
import pandas as pd
import pytest

from src.feature_selection import (
    load_features,
    select_top_features,
)


def test_load_features():
    X, y = load_features()

    assert X.shape == (1599, 11)
    assert len(y) == 1599
    assert "quality" not in X.columns


def test_selects_exactly_five_features():
    X, y = load_features()

    selector, scores, selected = select_top_features(X, y)

    assert len(selected) == 5
    assert selector.get_support().sum() == 5


def test_scores_contain_all_features():
    X, y = load_features()

    _, scores, _ = select_top_features(X, y)

    assert len(scores) == X.shape[1]
    assert scores["feature"].nunique() == X.shape[1]


def test_scores_are_finite():
    X, y = load_features()

    _, scores, _ = select_top_features(X, y)

    assert np.isfinite(scores["f_score"]).all()
    assert np.isfinite(scores["p_value"]).all()


def test_selected_features_match_highest_scores():
    X, y = load_features()

    _, scores, selected = select_top_features(X, y)

    expected = scores.nlargest(5, "f_score")["feature"].tolist()

    assert selected == expected


def test_selection_does_not_modify_input():
    X, y = load_features()

    original_X = X.copy(deep=True)
    original_y = y.copy(deep=True)

    select_top_features(X, y)

    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_series_equal(y, original_y)


def test_invalid_k_raises_error():
    X, y = load_features()

    with pytest.raises(ValueError):
        select_top_features(X, y, k=0)
