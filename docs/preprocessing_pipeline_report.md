# Week 2 - Integrated Preprocessing Pipeline Report

## 1. Objective

The objective of this implementation is to build a reusable, end-to-end
preprocessing pipeline for the Wine Quality Red dataset.

The pipeline combines data cleaning, feature engineering, stratified
train-test splitting, numerical preprocessing and training-only SMOTE
resampling.

The implementation is available in:

- `preprocessing/pipeline.py`
- `preprocessing/features.py`
- `preprocessing/transformers.py`

## 2. Dataset and Cleaning

The original Wine Quality Red dataset contains 1,599 records, 11 input
features and one target column, `quality`.

The cleaning stage removes duplicate records and prepares the dataset
for subsequent processing.

| Property | Value |
|---|---:|
| Original records | 1,599 |
| Duplicate records removed | 240 |
| Cleaned records | 1,359 |
| Input features before engineering | 11 |
| Target | `quality` |
| Missing values in original dataset | 0 |

The cleaned dataset is saved to:

`data/cleaned_dataset.csv`

## 3. Feature Engineering

The feature engineering module creates two derived features while
preserving the original columns.

### 3.1 Free Sulfur Dioxide Ratio

The `free_so2_ratio` feature represents the proportion of free sulfur
dioxide relative to total sulfur dioxide.

Conceptually:

\[
free\_so2\_ratio =
\frac{free\ sulfur\ dioxide}{total\ sulfur\ dioxide}
\]

A zero denominator is replaced with a missing value to avoid division
by zero.

This feature provides a relative measurement rather than relying only
on the absolute sulfur dioxide concentrations.

### 3.2 Alcohol Band

The `alcohol_band` feature categorizes alcohol content into three
groups using `pd.cut`.

| Category | Alcohol Range |
|---|---|
| Low | Up to 10 |
| Medium | Above 10 and up to 12 |
| High | Above 12 |

These are implementation-defined thresholds used for feature
categorization, not official wine-quality standards.

### 3.3 Features Used by the Model Pipeline

Although both derived features are generated, `alcohol_band` is
excluded from the integrated model input.

The pipeline uses `free_so2_ratio` and the original numerical
features, resulting in 12 numerical input features.

`alcohol_band` is excluded because the subsequent SMOTE implementation
interpolates numerical feature values. Directly applying ordinary
SMOTE to an encoded categorical variable could produce invalid
fractional category representations.

## 4. Train-Test Splitting

The cleaned and engineered dataset is split using stratified
train-test splitting.

Configuration:

| Parameter | Value |
|---|---:|
| Test size | 20% |
| Training proportion | 80% |
| Random state | 42 |
| Stratification target | `quality` |

The resulting dataset dimensions are:

| Partition | Records | Input Features |
|---|---:|---:|
| Training | 1,087 | 12 |
| Testing | 272 | 12 |

Stratification preserves approximately the same target-class
proportions across the training and testing partitions.

The testing partition is kept separate from fitting and resampling.

## 5. Preprocessing Transformers

The reusable transformer module uses Scikit-learn's `ColumnTransformer`
and `Pipeline` to apply transformations according to feature type.

### 5.1 Numerical Features

The numerical preprocessing pipeline consists of:

1. `SimpleImputer(strategy="median")`
2. `StandardScaler()`

Median imputation provides a fallback for missing numerical values.
StandardScaler then standardizes the numerical features.

### 5.2 Categorical Features

The reusable transformer also supports categorical features through:

1. `SimpleImputer(strategy="most_frequent")`
2. `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

This supports missing categorical values and categories that were
not observed during fitting.

The current integrated Wine Quality pipeline uses only numerical
model inputs. Therefore, the categorical branch is available in the
reusable transformer implementation but is not active in this run.

### 5.3 Preventing Data Leakage

The preprocessor is fitted only on the training partition using
`fit_transform_features()`.

The fitted transformer is then applied to the test partition through
`transform_features()`.

This ensures that test-set statistics are not used when estimating
imputation values or scaling parameters.

## 6. SMOTE Resampling

The pipeline applies SMOTE to the transformed training data only.

Implementation:

- Function: `apply_smote()`
- Source: `src/smote.py`
- Nearest neighbours: 5
- Random state: 42

SMOTE generates synthetic minority-class samples to balance the
training distribution.

The original testing partition is not resampled.

### 6.1 Training Distribution Before and After SMOTE

| Quality Class | Before SMOTE | After SMOTE |
|---:|---:|---:|
| 3 | 8 | 461 |
| 4 | 42 | 461 |
| 5 | 461 | 461 |
| 6 | 428 | 461 |
| 7 | 134 | 461 |
| 8 | 14 | 461 |
| **Total** | **1,087** | **2,766** |

After resampling, every training class contains 461 samples.

### 6.2 Testing Distribution

The testing distribution remains unchanged.

| Quality Class | Testing Samples |
|---:|---:|
| 3 | 2 |
| 4 | 11 |
| 5 | 116 |
| 6 | 107 |
| 7 | 33 |
| 8 | 3 |
| **Total** | **272** |

This separation prevents synthetic samples from entering the
evaluation dataset.

## 7. Validation and Output Dimensions

The integrated pipeline checks that the following transformed
datasets contain only finite numerical values:

- Processed training features.
- Processed testing features.
- SMOTE-resampled training features.

The output dimensions are:

| Dataset | Shape |
|---|---|
| Processed training features | `(1087, 12)` |
| Processed testing features | `(272, 12)` |
| Resampled training features | `(2766, 12)` |

These checks help detect invalid numerical values before subsequent
model-training stages.

## 8. Saved Artifacts

The pipeline persists the cleaned dataset, fitted preprocessor and
prepared datasets.

| Artifact | Purpose |
|---|---|
| `data/cleaned_dataset.csv` | Cleaned original dataset |
| `models/preprocessor.joblib` | Fitted preprocessing transformer |
| `data/processed/prepared_data.joblib` | Prepared training, testing and resampled datasets |

The serialized prepared-data dictionary contains:

- `X_train`
- `X_test`
- `y_train`
- `y_test`
- `X_train_resampled`
- `y_train_resampled`
- `feature_names`
- `test_size`
- `random_state`

These artifacts allow subsequent stages to reuse the preprocessing
results without repeating the entire preparation workflow.

## 9. Execution Workflow

The complete execution sequence is:

1. Load the original Wine Quality dataset.
2. Clean the dataset.
3. Generate the derived features.
4. Separate the input features and target.
5. Exclude `alcohol_band` from model inputs.
6. Perform stratified train-test splitting.
7. Fit numerical preprocessing on the training partition.
8. Transform the testing partition using the fitted preprocessor.
9. Apply SMOTE exclusively to the transformed training partition.
10. Validate numerical outputs.
11. Persist the cleaned dataset, fitted preprocessor and prepared data.

The implementation can be executed using:

`python -m preprocessing.pipeline`

## 10. Conclusion

The integrated preprocessing pipeline combines data cleaning, feature
engineering, stratified splitting, numerical transformations and
training-only SMOTE resampling into a reusable workflow.

The final training dataset contains 1,087 original samples before
resampling and 2,766 samples after balancing. The untouched testing
dataset contains 272 samples.

Preprocessing transformations are fitted exclusively on training
data, and SMOTE is applied only to that partition. These decisions
help prevent data leakage and preserve a separate testing dataset
for subsequent model evaluation.

This implementation completes the integrated data-preparation stage.
It does not itself train a classification model or report final
predictive performance.
