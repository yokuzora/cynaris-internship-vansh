# Train/Test Split and Cross-Validation Report

## 1. Objective

Study train/test splitting and cross-validation using
the Wine Quality red wine dataset.

Compare:
- Stratified and unstratified train/test splitting.
- K-Fold and Stratified K-Fold cross-validation.

## 2. Dataset

- Dataset: Wine Quality (Red Wine)
- Total samples: 1599
- Features: 11
- Target: quality
- Classes: 3, 4, 5, 6, 7, 8

## 3. Train/Test Split

- Training samples: 1279 (80%)
- Testing samples: 320 (20%)
- Random state: 42

Stratified splitting preserved approximately the original
class proportions across training and testing datasets.

Unstratified splitting showed greater variation,
particularly for minority classes.

## 4. Cross-Validation Configuration

- Model: Logistic Regression
- Preprocessing: StandardScaler
- Pipeline: Scikit-Learn Pipeline
- Number of folds: 5
- Random state: 42
- Metrics: Accuracy and Balanced Accuracy

The Pipeline ensures scaling is fitted independently
inside each training fold, preventing data leakage.

## 5. Experimental Results

| Metric | K-Fold | Stratified K-Fold |
|---|---:|---:|
| Mean Accuracy | 0.5910 | 0.5997 |
| Accuracy Std. Dev. | 0.0403 | 0.0144 |
| Mean Balanced Accuracy | 0.3123 | 0.2821 |
| Balanced Accuracy Std. Dev. | 0.0597 | 0.0155 |

## 6. Observations

1. Stratified K-Fold achieved slightly higher mean accuracy.
2. Stratified K-Fold produced more consistent fold scores.
3. Ordinary K-Fold achieved higher balanced accuracy in this experiment.
4. The difference between accuracy and balanced accuracy
   highlights the effect of class imbalance.
5. Accuracy alone is insufficient for evaluating this dataset.

## 7. Conclusion

Stratified splitting and Stratified K-Fold are useful
for classification problems with imbalanced target classes.

Cross-validation provides a more reliable estimate of
model performance than relying on a single split.

Balanced accuracy should be considered alongside
ordinary accuracy when evaluating imbalanced datasets.

## 8. Testing

- Dedicated tests: 6 passed.
- Full project test suite: 67 passed.
- Failed tests: 0.
- Existing warning: Seaborn PendingDeprecationWarning.