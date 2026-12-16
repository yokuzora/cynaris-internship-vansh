import pandas as pd

from src.feature_encoding import (
    create_sample_dataset,
    encode_target,
    encode_nominal_features,
    encode_ordinal_features,
)


def test_sample_dataset_structure():
    data = create_sample_dataset()

    assert data.shape == (6, 4)
    assert list(data.columns) == [
        "city",
        "education",
        "device",
        "purchased",
    ]


def test_label_encoding():
    data = create_sample_dataset()
    encoded = encode_target(data)

    assert len(encoded) == len(data)
    assert set(encoded.unique()) == {0, 1}
    assert encoded[data["purchased"] == "No"].eq(0).all()
    assert encoded[data["purchased"] == "Yes"].eq(1).all()


def test_one_hot_encoding():
    data = create_sample_dataset()
    encoded = encode_nominal_features(data)

    assert encoded.shape == (6, 7)
    assert encoded.isin([0.0, 1.0]).all().all()

    # Each original categorical feature has exactly one active category.
    assert encoded.filter(like="city_").sum(axis=1).eq(1).all()
    assert encoded.filter(like="device_").sum(axis=1).eq(1).all()


def test_ordinal_encoding():
    data = create_sample_dataset()
    encoded = encode_ordinal_features(data)

    expected = {
        "School": 0,
        "Bachelor's": 1,
        "Master's": 2,
        "PhD": 3,
    }

    assert encoded.shape == (6, 1)

    for index, education in enumerate(data["education"]):
        assert encoded.iloc[index, 0] == expected[education]


def test_encoding_does_not_modify_original_data():
    data = create_sample_dataset()
    original = data.copy(deep=True)

    encode_target(data)
    encode_nominal_features(data)
    encode_ordinal_features(data)

    pd.testing.assert_frame_equal(data, original)
