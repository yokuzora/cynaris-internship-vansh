"""Tests for the Pandas data manipulation workflow."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.pandas_manipulation import (
    build_state_lookup,
    demonstrate_filtering,
    demonstrate_groupby,
    demonstrate_merge,
    demonstrate_pivot_table,
    export_data,
    load_census_data,
)


@pytest.fixture
def census_data():
    """Create a small Census-like dataset for testing."""

    return pd.DataFrame(
        [
            # State-level total records
            ["01", "000", "STATE", "State One", "Total", 2_000_000],
            ["02", "000", "STATE", "State Two", "Total", 2_000_000],
            # District 1: Total, Rural, Urban
            ["01", "001", "DISTRICT", "District A", "Total", 1_500_000],
            ["01", "001", "DISTRICT", "District A", "Rural", 900_000],
            ["01", "001", "DISTRICT", "District A", "Urban", 600_000],
            # District 2: Total, Rural, Urban
            ["01", "002", "DISTRICT", "District B", "Total", 500_000],
            ["01", "002", "DISTRICT", "District B", "Rural", 300_000],
            ["01", "002", "DISTRICT", "District B", "Urban", 200_000],
            # District 3: Total, Rural, Urban
            ["02", "003", "DISTRICT", "District C", "Total", 2_000_000],
            ["02", "003", "DISTRICT", "District C", "Rural", 1_000_000],
            ["02", "003", "DISTRICT", "District C", "Urban", 1_000_000],
        ],
        columns=["State", "District", "Level", "Name", "TRU", "TOT_P"],
    )


def test_load_census_data_preserves_identifiers(tmp_path):
    """Verify that administrative codes remain strings."""

    path = tmp_path / "census.csv"
    pd.DataFrame(
        {
            "State": ["01"],
            "District": ["001"],
            "Subdistt": ["00000"],
            "Town/Village": ["000001"],
            "Ward": ["0001"],
            "EB": ["000001"],
        }
    ).to_csv(path, index=False)

    result = load_census_data(path)

    assert result.loc[0, "State"] == "01"
    assert result.loc[0, "Subdistt"] == "00000"


def test_load_census_data_missing_file(tmp_path):
    """Verify that a missing dataset raises an error."""

    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_census_data(missing_path)


def test_filtering_returns_district_totals(census_data):
    """Verify that filtering excludes state and rural/urban records."""

    result = demonstrate_filtering(census_data)

    assert len(result) == 3
    assert (result["Level"] == "DISTRICT").all()
    assert (result["TRU"] == "Total").all()


def test_groupby_calculates_state_population(census_data):
    """Verify state-level population aggregation."""

    districts = demonstrate_filtering(census_data)
    result = demonstrate_groupby(districts)

    state_one = result.loc[result["State"] == "01"].iloc[0]

    assert state_one["total_district_population"] == 2_000_000
    assert state_one["district_count"] == 2


def test_build_state_lookup(census_data):
    """Verify state-level lookup generation."""

    result = build_state_lookup(census_data)

    assert len(result) == 2
    assert "State_Name" in result.columns
    assert "State_Population" in result.columns


def test_merge_matches_districts_to_states(census_data):
    """Verify that district records receive correct state metadata."""

    districts = demonstrate_filtering(census_data)
    states = build_state_lookup(census_data)

    result = demonstrate_merge(districts, states)

    assert len(result) == 3
    assert result["State_Name"].notna().all()


def test_merge_raises_for_unmatched_state(census_data):
    """Verify that unmatched state codes raise an error."""

    districts = demonstrate_filtering(census_data)
    states = build_state_lookup(census_data)

    districts.loc[districts.index[0], "State"] = "99"

    with pytest.raises(ValueError):
        demonstrate_merge(districts, states)


def test_pivot_table_calculates_rural_urban_population(census_data):
    """Verify rural and urban population aggregation."""

    states = build_state_lookup(census_data)
    result = demonstrate_pivot_table(census_data, states)

    state_one = result.loc[result["State_Name"] == "State One"].iloc[0]

    assert state_one["Rural"] == 1_200_000
    assert state_one["Urban"] == 800_000


def test_export_data_creates_matching_files(census_data, tmp_path):
    """Verify CSV and Parquet exports contain equivalent data."""

    states = build_state_lookup(census_data)
    districts = demonstrate_filtering(census_data)
    merged = demonstrate_merge(districts, states)

    export_data(merged, tmp_path)

    csv_path = tmp_path / "census_district_summary.csv"
    parquet_path = tmp_path / "census_district_summary.parquet"

    assert csv_path.exists()
    assert parquet_path.exists()

    identifiers = ["State", "District"]
    csv_data = pd.read_csv(
        csv_path,
        dtype={column: "string" for column in identifiers},
    )
    parquet_data = pd.read_parquet(parquet_path)

    assert_frame_equal(csv_data, parquet_data, check_dtype=False)
