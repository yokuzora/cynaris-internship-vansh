# Train/Test Split and Cross-Validation Report

## 1. Objective

Evaluate train/test splitting and cross-validation using the red-wine subset of
the Wine Quality dataset. The analysis compares:

- Stratified and unstratified train/test splitting.
- Ordinary K-Fold cross-validation.
- Stratified K-Fold cross-validation.

## 2. Dataset and Target

| Item | Value |
|---|---:|
| Dataset | Wine Quality: Red Wine |
| Total samples | 1,599 |
| Input features | 11 |
| Target | `quality` |
| Target classes | 3, 4, 5, 6, 7, 8 |

The feature matrix has shape `(1599, 11)`, and the target vector contains 1,599
values.

## 3. Train/Test Split

The implementation creates an 80/20 split:

- Training samples: 1,279
- Testing samples: 320
- Random state: 42
- Test fraction: 20%

The same random state is used for both split modes. When stratification is
enabled, `quality` is passed as the stratification target. When it is disabled,
`quality` is not used to construct the split.

### 3.1 Observed Class Distributions

The implementation was run directly, and the following normalized class
distributions were printed. Values are proportions and were rounded to three
decimal places by the script.

| Quality | Unstratified Training | Unstratified Testing | Stratified Training | Stratified Testing |
|---:|---:|---:|---:|---:|
| 3 | 0.007 | 0.003 | 0.006 | 0.006 |
| 4 | 0.034 | 0.031 | 0.033 | 0.034 |
| 5 | 0.431 | 0.406 | 0.426 | 0.425 |
| 6 | 0.396 | 0.412 | 0.399 | 0.400 |
| 7 | 0.123 | 0.131 | 0.124 | 0.125 |
| 8 | 0.010 | 0.016 | 0.012 | 0.009 |

The stratified split produced class distributions that were more similar
between the training and testing partitions. The unstratified split showed
larger differences, particularly in the less-frequent classes.

## 4. Cross-Validation Method

Cross-validation is performed on the 1,279-sample stratified training partition.
The 320-sample holdout testing partition is retained and not used for
cross-validation.

Both cross-validation methods use:

- Five folds.
- `shuffle=True`.
- Random state 42.
- The evaluation metrics of accuracy and balanced accuracy.
- A scikit-learn pipeline containing `StandardScaler` and `LogisticRegression`.

`LogisticRegression` is configured with:

- `max_iter=2000`
- Random state 42

The pipeline ensures that feature standardization is fitted independently
within each training fold, preventing preprocessing statistics from the
validation fold from being used during training.

### 4.1 Ordinary K-Fold

Ordinary K-Fold divides the training data into five shuffled folds without
using `quality` to construct the fold partitions.

### 4.2 Stratified K-Fold

Stratified K-Fold creates five shuffled folds while preserving approximate
class proportions in each fold. The implementation also uses random state 42.

## 5. Experimental Results

The following metrics are from a direct execution of
`python src/model_validation.py` in the current environment.

| Metric | K-Fold | Stratified K-Fold |
|---|---:|---:|
| Mean accuracy | 0.5942 | 0.5989 |
| Accuracy standard deviation | 0.0260 | 0.0155 |
| Mean balanced accuracy | 0.2993 | 0.3104 |
| Balanced accuracy standard deviation | 0.0335 | 0.0695 |

### 5.1 Fold-Level Scores

| Fold | K-Fold Accuracy | K-Fold Balanced Accuracy | Stratified Accuracy | Stratified Balanced Accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.6133 | 0.2739 | 0.5898 | 0.2741 |
| 2 | 0.5625 | 0.3640 | 0.5898 | 0.2666 |
| 3 | 0.5625 | 0.2925 | 0.6211 | 0.2792 |
| 4 | 0.6133 | 0.2930 | 0.6133 | 0.4489 |
| 5 | 0.6196 | 0.2728 | 0.5804 | 0.2831 |

*Note: Fold-level scores are displayed to four decimal places.
Aggregate means and standard deviations are calculated using the
underlying unrounded scores, so minor differences may occur when
recalculating from the displayed values.*

The fold-level values preserve the complete experimental result rather than
only reporting aggregate means.

## 6. Observations

1. Stratified K-Fold achieved a slightly higher mean accuracy: `0.5989`
   compared with `0.5942` for ordinary K-Fold.
2. Stratified K-Fold produced a lower accuracy standard deviation: `0.0155`
   compared with `0.0260` for ordinary K-Fold.
3. Stratified K-Fold achieved a higher mean balanced accuracy: `0.3104`
   compared with `0.2993` for ordinary K-Fold.
4. Ordinary K-Fold produced a lower balanced-accuracy standard deviation:
   `0.0335` compared with `0.0695` for Stratified K-Fold.
5. The difference between accuracy and balanced accuracy reflects the unequal
   class distribution in the Wine Quality target.
6. Accuracy alone should not be the only metric considered for this
   imbalanced classification task.

In this run, Stratified K-Fold was more consistent for accuracy but less
consistent for balanced accuracy. The unusually high Stratified-K-Fold
balanced-accuracy score of `0.4489` in one fold contributes to the larger
standard deviation.

## 7. Limitations and Warnings

This experiment reports cross-validation performance on the training partition
and does not report holdout-test performance. It therefore does not provide a
final estimate of generalization performance on the retained 320-sample test
set.

The direct execution of `python src/model_validation.py` produced
a scikit-learn `UserWarning` indicating that some predicted
classes were absent from the corresponding validation fold's
ground-truth labels (`y_true`).

This can occur when validation-fold class composition is sparse.
It can affect the interpretation of fold-level balanced accuracy.

A separate run of the project pipeline test produced a Joblib warning stating
that Windows physical-core detection failed and that the process would use
logical-core detection instead. This warning concerns resource detection and
is not evidence of a model-validation failure.

Balanced accuracy can still be sensitive to fold composition because some
wine-quality classes have very few samples.

## 8. Testing

The model-validation test module contains six dedicated tests:

- 6 dedicated tests passed.

The latest available full project pytest output reports:

- 94 tests passed.
- One warning: Seaborn `PendingDeprecationWarning` from
  `set_bad`/`set_extremes` behavior in the EDA test.
- 0 failures.

The test suite verifies data dimensions, split sizes, target presence, model
pipeline construction, and finite five-fold accuracy scores. It does not
assert aggregate or fold-level model metrics.

## 9. Conclusion

In this execution, Stratified K-Fold achieved slightly higher mean accuracy
and mean balanced accuracy than ordinary K-Fold. It also had lower accuracy
variation, while ordinary K-Fold had lower balanced-accuracy variation.

Stratified splitting and Stratified K-Fold are appropriate for this dataset
because the Wine Quality target is imbalanced. However, the cross-validation
comparison should be interpreted together with fold-level scores and balanced
accuracy rather than accuracy alone.
