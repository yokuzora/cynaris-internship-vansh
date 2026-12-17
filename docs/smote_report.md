
# SMOTE: Handling Imbalanced Data

## 1. Objective

The objective was to address class imbalance in the Wine Quality dataset using Synthetic Minority Over-sampling Technique (SMOTE).

## 2. Dataset Overview

- Dataset: Red Wine Quality
- Total samples: 1,599
- Features: 11 numerical features
- Target: Wine quality (3–8)
- Classes: 6

The training dataset contained a significant class imbalance, particularly in quality classes 3, 4 and 8.

## 3. Methodology

The following workflow was implemented:

1. Load the dataset.
2. Separate features and target labels.
3. Perform an 80:20 stratified train-test split.
4. Fit StandardScaler using training features only.
5. Transform training and test features.
6. Apply SMOTE exclusively to the training dataset.
7. Preserve the original test dataset for subsequent evaluation.

SMOTE was implemented using NumPy and Scikit-learn's NearestNeighbors.

For each synthetic sample, an existing minority-class sample and one of its nearest neighbours were selected. A new sample was generated through linear interpolation:

X_new = X_i + λ(X_neighbor - X_i)

where λ is a random value between 0 and 1.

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

- SMOTE was applied only after splitting the dataset to prevent data leakage.
- The scaler was fitted exclusively on training data.
- The test dataset remained untouched.
- Synthetic samples are interpolations, not real observations.
- Aggressive oversampling of very small classes may increase overfitting.
- Wine quality is ordinal, whereas standard SMOTE treats the target classes as nominal categories. This is a methodological limitation.

## 7. Conclusion

SMOTE successfully balanced the six wine-quality classes in the training dataset.

The implementation preserves the original test set and avoids preprocessing leakage by fitting the scaler only on training data.

The resulting dataset is suitable for subsequent classification experiments, although model evaluation is necessary to determine whether oversampling improves minority-class performance.
