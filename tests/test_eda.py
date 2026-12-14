import numpy as np
import pandas as pd

from src import eda


def sample_dataframe():
    values = np.arange(20, dtype=float)

    return pd.DataFrame(
        {
            "alcohol": values + 8,
            "volatile acidity": 1.0 - values * 0.02,
            "fixed acidity": values * 0.1 + 5,
            "quality": [5] * 10 + [6] * 10,
        }
    )


def test_load_dataset(tmp_path):
    data = sample_dataframe()
    file_path = tmp_path / "sample.csv"
    data.to_csv(file_path, sep=";", index=False)

    loaded = eda.load_dataset(file_path)

    assert loaded.shape == data.shape
    assert list(loaded.columns) == list(data.columns)


def test_generate_five_observations():
    observations = eda.generate_observations(sample_dataframe())

    assert len(observations) == 5
    assert "20 records" in observations[0]
    assert "0 missing values" in observations[1]


def test_plot_distributions(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "RESULTS_DIR", tmp_path)

    eda.plot_distributions(sample_dataframe())

    output = tmp_path / "numeric_distributions.png"
    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_correlation_heatmap(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "RESULTS_DIR", tmp_path)

    eda.plot_correlation_heatmap(sample_dataframe())

    output = tmp_path / "correlation_heatmap.png"
    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_quality_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "RESULTS_DIR", tmp_path)

    eda.plot_quality_counts(sample_dataframe())

    output = tmp_path / "quality_counts.png"
    assert output.exists()
    assert output.stat().st_size > 0
