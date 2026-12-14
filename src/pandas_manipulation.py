"""Pandas data manipulation using Census of India 2011 data."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/processed/census_2011.csv")
OUTPUT_DIR = Path("data/processed")

ID_COLUMNS = [
    "State",
    "District",
    "Subdistt",
    "Town/Village",
    "Ward",
    "EB",
]

DISPLAY_COLUMNS = [
    "State",
    "District",
    "Level",
    "Name",
    "TRU",
    "TOT_P",
]


def load_census_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load Census data while preserving administrative codes."""

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    identifier_types = {column: "string" for column in ID_COLUMNS}
    return pd.read_csv(path, dtype=identifier_types)


def inspect_dataset(dataframe: pd.DataFrame) -> None:
    """Display the dataset structure and sample records."""

    print("\n--- Dataset Overview ---")
    print("Shape:", dataframe.shape)

    print("\n--- Data Types ---")
    print(dataframe.dtypes.to_string())

    print("\n--- First 10 Records ---")
    print(dataframe[DISPLAY_COLUMNS].head(10).to_string(index=False))


def demonstrate_filtering(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Filter districts with a total population above one million."""

    # Select district-level records representing total population.
    districts = dataframe.loc[
        (dataframe["Level"] == "DISTRICT") & (dataframe["TRU"] == "Total")
    ].copy()

    # Filter districts with a population greater than one million.
    filtered = districts.loc[
        districts["TOT_P"] > 1_000_000,
        ["State", "District", "Name", "TOT_P"],
    ]

    print("\n--- Districts with Population Above 1 Million ---")
    print(filtered.head(10).to_string(index=False))
    print("Matching districts:", len(filtered))

    return districts


def demonstrate_groupby(districts: pd.DataFrame) -> pd.DataFrame:
    """Calculate total district population for each state."""

    # Group districts by state and calculate summary statistics.
    state_summary = districts.groupby("State", as_index=False).agg(
        total_district_population=("TOT_P", "sum"),
        district_count=("District", "nunique"),
    )

    print("\n--- State-wise Population Summary ---")
    print(state_summary.head(10).to_string(index=False))

    return state_summary


def build_state_lookup(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create a lookup table containing state-level information."""

    # Keep only state-level records representing total population.
    states = dataframe.loc[
        (dataframe["Level"] == "STATE") & (dataframe["TRU"] == "Total"),
        ["State", "Name", "TOT_P"],
    ].copy()

    return states.rename(
        columns={
            "Name": "State_Name",
            "TOT_P": "State_Population",
        }
    )


def demonstrate_merge(
    districts: pd.DataFrame,
    state_lookup: pd.DataFrame,
) -> pd.DataFrame:
    """Merge district records with their corresponding state information."""

    # Join district records to state metadata using the state code.
    merged = districts.merge(
        state_lookup,
        on="State",
        how="left",
        validate="many_to_one",
    )

    if merged["State_Name"].isna().any():
        raise ValueError("Some districts could not be matched to a state.")

    print("\n--- Merged District and State Data ---")
    print(
        merged[["State", "State_Name", "Name", "TOT_P", "State_Population"]]
        .head(10)
        .to_string(index=False)
    )
    print("Merged records:", len(merged))

    return merged


def demonstrate_pivot_table(
    dataframe: pd.DataFrame,
    state_lookup: pd.DataFrame,
) -> pd.DataFrame:
    """Compare rural and urban populations across states."""

    # Select district-level Rural and Urban records only.
    geography = dataframe.loc[
        (dataframe["Level"] == "DISTRICT")
        & (dataframe["TRU"].isin(["Rural", "Urban"])),
        ["State", "Name", "TRU", "TOT_P"],
    ].copy()

    # Attach state names before creating the pivot table.
    geography = geography.merge(
        state_lookup[["State", "State_Name"]],
        on="State",
        how="left",
        validate="many_to_one",
    )

    # Aggregate population by state and settlement type.
    pivot = geography.pivot_table(
        index="State_Name",
        columns="TRU",
        values="TOT_P",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()

    pivot.columns.name = None

    print("\n--- Rural vs Urban Population by State ---")
    print(pivot.head(10).to_string(index=False))

    return pivot


def export_data(
    dataframe: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Export the DataFrame to CSV and Parquet formats."""

    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "census_district_summary.csv"
    parquet_path = output_dir / "census_district_summary.parquet"

    dataframe.to_csv(csv_path, index=False)
    dataframe.to_parquet(parquet_path, index=False, engine="pyarrow")

    csv_size = csv_path.stat().st_size
    parquet_size = parquet_path.stat().st_size

    print("\n--- Export Results ---")
    print(f"CSV: {csv_path} ({csv_size:,} bytes)")
    print(f"Parquet: {parquet_path} ({parquet_size:,} bytes)")

    if parquet_size > 0:
        reduction = (1 - parquet_size / csv_size) * 100
        print(f"Parquet size reduction: {reduction:.2f}%")


def main() -> None:
    """Execute the complete Pandas manipulation workflow."""

    dataframe = load_census_data()

    inspect_dataset(dataframe)

    districts = demonstrate_filtering(dataframe)
    demonstrate_groupby(districts)

    state_lookup = build_state_lookup(dataframe)
    merged_data = demonstrate_merge(districts, state_lookup)

    demonstrate_pivot_table(dataframe, state_lookup)

    export_data(merged_data)


if __name__ == "__main__":
    main()
