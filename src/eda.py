from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for saving plots

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_PATH = Path("data/winequality-red.csv")
RESULTS_DIR = Path("results/eda")


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the Wine Quality dataset."""
    return pd.read_csv(path, sep=";")


def inspect_dataset(df: pd.DataFrame) -> None:
    """Display dataset structure, statistics and missing values."""
    print("\n--- Dataset Information ---")
    df.info()

    print("\n--- Statistical Summary ---")
    print(df.describe())

    print("\n--- Missing Values ---")
    print(df.isnull().sum())


def plot_distributions(df: pd.DataFrame) -> None:
    """Plot distributions of all numeric columns."""
    numeric_columns = df.select_dtypes(include=np.number).columns

    rows = int(np.ceil(len(numeric_columns) / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows))
    axes = np.array(axes).flatten()

    for index, column in enumerate(numeric_columns):
        sns.histplot(df[column].dropna(), kde=True, ax=axes[index])
        axes[index].set_title(f"Distribution of {column}")
        axes[index].set_xlabel(column)

    for index in range(len(numeric_columns), len(axes)):
        axes[index].set_visible(False)

    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "numeric_distributions.png", dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Visualise correlations between numeric features."""
    correlation = df.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
    )

    ax.set_title("Wine Quality Feature Correlation")
    fig.tight_layout()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def plot_quality_counts(df: pd.DataFrame) -> None:
    """Plot the ten most frequent quality categories."""
    quality_counts = df["quality"].value_counts().head(10).sort_index()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        x=quality_counts.index.astype(str),
        y=quality_counts.values,
        ax=ax,
    )

    ax.set_title("Wine Quality Category Counts")
    ax.set_xlabel("Quality")
    ax.set_ylabel("Number of Records")

    fig.tight_layout()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "quality_counts.png", dpi=150)
    plt.close(fig)


def generate_observations(df: pd.DataFrame) -> list[str]:
    """Generate five data-driven observations."""
    observations = []

    observations.append(
        f"The dataset contains {df.shape[0]} records and {df.shape[1]} columns."
    )

    missing_total = int(df.isnull().sum().sum())
    observations.append(f"The dataset contains {missing_total} missing values.")

    observations.append(
        f"The average wine quality score is {df['quality'].mean():.2f}."
    )

    observations.append(
        f"The most frequent quality score is {df['quality'].mode().iloc[0]}."
    )

    correlation = df.corr(numeric_only=True)["quality"].drop("quality")
    strongest_feature = correlation.abs().idxmax()
    observations.append(
        f"{strongest_feature} has the strongest absolute correlation "
        f"with quality ({correlation[strongest_feature]:.3f})."
    )

    return observations


def main() -> None:
    """Run the complete exploratory data analysis."""
    df = load_dataset()

    inspect_dataset(df)

    print("\n--- EDA Observations ---")
    for number, observation in enumerate(generate_observations(df), start=1):
        print(f"{number}. {observation}")

    plot_distributions(df)
    plot_correlation_heatmap(df)
    plot_quality_counts(df)

    print(f"\nEDA plots saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
