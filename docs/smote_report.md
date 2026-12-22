# SMOTE: Handling Imbalanced Data

## 1. Objective

The objective was to address class imbalance in the Wine Quality
dataset using the Synthetic Minority Over-sampling Technique (SMOTE).

## 2. Dataset Overview

- Dataset: Red Wine Quality
- Original samples: 1,599
- Input features: 11 numerical features
- Target: Wine quality (classes 3 to 8)
- Number of classes: 6

The training dataset exhibited significant class imbalance,
particularly in quality classes 3, 4 and 8.

## 3. Methodology

The standalone SMOTE workflow follows these steps:

1. Load the dataset.
2. Separate input features and target labels.
3. Perform an 80:20 stratified train-test split.
4. Fit StandardScaler using training features only.
5. Transform training and test features.
6. Apply SMOTE exclusively to the training dataset.
7. Preserve the original test dataset for evaluation.

SMOTE was implemented using NumPy and
Scikit-learn's NearestNeighbors.

For each synthetic sample, an existing minority-class sample and
one of its nearest neighbours were selected.

A synthetic sample was generated through linear interpolation:

    X_new = X_i + lambda * (X_neighbor - X_i)

where lambda is a random value between 0 and 1.

The default number of nearest neighbours was 5.

## 4. Results

### Training distribution before SMOTE

| Quality | Samples |
|---|---:|
| 3 | 8 |
| 4 | 42 |
| 5 | 545 |
| 6 | 510 |
| 7 | 159 |
| 8 | 15 |

### Training distribution after SMOTE

| Quality | Samples |
|---|---:|
| 3 | 545 |
| 4 | 545 |
| 5 | 545 |
| 6 | 545 |
| 7 | 545 |
| 8 | 545 |

### Dataset dimensions

| Dataset | Samples | Features |
|---|---:|---:|
| Original training | 1,279 | 11 |
| Resampled training | 3,270 | 11 |
| Test | 320 | 11 |

All six classes were successfully balanced to 545 samples each.

## 5. Implementation Details

- NumPy: Synthetic sample generation and interpolation.
- Pandas: Dataset manipulation and class distribution analysis.
- Scikit-learn: NearestNeighbors, StandardScaler and train-test splitting.
- Matplotlib: Class distribution visualisation.
- Pytest: Automated validation.

## 6. Important Considerations

- SMOTE was applied only after splitting the dataset to prevent
  data leakage.
- The scaler was fitted exclusively on training data.
- The test dataset remained untouched.
- Synthetic samples are interpolations, not real observations.
- Aggressive oversampling of very small classes may increase
  overfitting.
- Wine quality is ordinal, whereas standard SMOTE treats target
  classes as nominal categories. This is a methodological limitation.

## 7. Conclusion

The standalone SMOTE implementation successfully balanced all
six wine-quality classes in the training dataset.

The implementation preserves the original test set and avoids
preprocessing leakage by fitting the scaler only on training data.

The resulting dataset is suitable for subsequent classification
experiments. Model evaluation is necessary to determine whether
oversampling improves minority-class performance.

## 8. Relationship to the Integrated Pipeline

The standalone experiment above is separate from the integrated
preprocessing workflow implemented in:

    preprocessing/pipeline.py

The integrated workflow additionally performs duplicate removal,
feature engineering, imputation and reusable preprocessing.

Its results are:

- Cleaned records: 1,359
- Original training samples: 1,087
- Resampled training samples: 2,766
- Test samples: 272
- Numerical input features: 12
- Samples per class after SMOTE: 461

The integrated pipeline and its persisted artifacts are documented
separately. The results above should not be confused with the
standalone SMOTE experiment.