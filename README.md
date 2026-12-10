# Cynaris AI/ML Internship

## Week 1 — Python for Machine Learning

This repository contains practical implementations of Python data-processing fundamentals as part of the Cynaris AI/ML internship.

## Modules

### 1. NumPy Fundamentals

Topics covered:
- Creating 1D, 2D and 3D arrays
- Understanding array dimensions and shapes
- Broadcasting
- Vectorised operations
- Matrix multiplication
- Statistical analysis using mean, standard deviation and correlation

**Dataset:** UCI Wine Quality — Red Wine Dataset

Source: https://archive.ics.uci.edu/dataset/186/wine+quality

- Records: 1,599
- Features: 11
- Target: Quality

Implementation: `src/numpy_fundamentals.py`

### 2. Pandas for Data Manipulation

Topics covered:
- Loading and inspecting datasets
- Data types and identifier preservation
- Filtering and selecting records
- GroupBy aggregations
- Merging DataFrames
- Pivot tables
- Exporting data to CSV and Parquet

**Dataset:** Census of India 2011 — Primary Census Abstract

Source: https://censusindia.gov.in/nada/index.php/catalog/6191

The workflow uses district-level population records to demonstrate data manipulation and aggregation.

Implementation: `src/pandas_manipulation.py`

Generated outputs:
- `data/processed/census_district_summary.csv`
- `data/processed/census_district_summary.parquet`

## Project Structure

```text
.
├── app/
├── data/
│   ├── raw/
│   ├── processed/
│   └── winequality-red.csv
├── docs/
├── notebooks/
├── results/
├── src/
│   ├── inspect_dataset.py
│   ├── numpy_fundamentals.py
│   └── pandas_manipulation.py
├── tests/
│   ├── test_numpy_fundamentals.py
│   └── test_pandas_manipulation.py
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

## Execution

Run NumPy implementation:

```powershell
python src/numpy_fundamentals.py
```

Run Pandas implementation:

```powershell
python src/pandas_manipulation.py
```

Run dataset inspection:

```powershell
python src/inspect_dataset.py
```

## Testing

Run the complete test suite:

```powershell
python -m pytest tests/ -v
```

Check code formatting:

```powershell
python -m black --check src/ tests/
```

## Current Status

- Week 1, Day 1: NumPy Fundamentals
- Pandas for Data Manipulation: Implementation and tests completed; documentation and final review in progress.


## Data Loading, Cleaning and Inspection

The wine quality workflow uses NumPy, Pandas and Scikit-learn.

### Workflow
1. Load the UCI Wine Quality dataset.
2. Inspect dimensions, data types, missing values, duplicates and infinite values.
3. Remove invalid target records and duplicate rows.
4. Replace infinite feature values with missing values.
5. Split data into training and testing sets.
6. Impute missing features using median imputation.
7. Standardize features using StandardScaler.
8. Export the cleaned dataset.

### Run

```bash
python src/inspect_dataset.py
python src/data_cleaning.py
```

### Test

```bash
python -m pytest tests/ -v
```

The preprocessing pipeline fits transformations only on training data to prevent data leakage.
## Summary
Completed the Week 1 AI/ML data processing and cleaning tasks.

## Work completed
- Implemented NumPy array operations, broadcasting and vectorisation.
- Implemented Pandas data manipulation using the Census 2011 dataset.
- Added Wine Quality dataset inspection.
- Implemented duplicate removal, invalid-value handling and feature preprocessing using Scikit-learn.
- Added automated tests for data cleaning and preprocessing.
- Updated project dependencies and documentation.

## Validation
- 20 automated tests passed.
- Black formatting check passed.
- Dependency check passed.

## How to test
```bash
python src/inspect_dataset.py
python src/data_cleaning.py
python -m pytest tests/ -v
```

## Notes
Preprocessing uses a Scikit-learn pipeline with median imputation and standardisation. Transformations are fitted on training data only to prevent data leakage.

@'

## Exploratory Data Analysis (EDA)

The Wine Quality dataset is analysed using Pandas, NumPy, Matplotlib and Seaborn.

### Analysis performed

1. Dataset inspection using `describe()`, `info()` and `isnull().sum()`.
2. Distribution plots for all numeric columns.
3. Pearson correlation heatmap.
4. Quality score frequency analysis.
5. Five data-driven observations and an EDA narrative.

### Generated visualisations

- `results/eda/numeric_distributions.png`
- `results/eda/correlation_heatmap.png`
- `results/eda/quality_counts.png`

### EDA report

See `docs/eda_report.md` for the findings, interpretation and recommendations.

### Run

```bash
python src/eda.py

```powershell
python -m pytest tests/ -v