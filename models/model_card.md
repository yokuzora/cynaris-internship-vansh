# Model Card: DecisionTreeClassifier_depth5

## 1. Model Overview

- Model: DecisionTreeClassifier_depth5
- Task: Multiclass wine-quality classification
- Target: `quality`
- Model selection criterion: Balanced accuracy
- Selection date: 2026-12-24

## 2. Training Data

- Dataset: Wine Quality Red
- Original dataset records: 1,599
- Cleaned dataset records: 1,359
- Original training samples: 1087
- Training samples after SMOTE: 2766
- Holdout test samples: 272
- Input features: 12
- Random state: 42

The test partition was not used for model fitting.

## 3. Model Configuration

The selected Decision Tree uses:

- `max_depth=5`
- `random_state=42`

The classifier was retrained using the complete SMOTE-resampled
training partition.

## 4. Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 0.338235 |
| Balanced accuracy | 0.349846 |

The Decision Tree achieved the highest balanced accuracy among the
three evaluated candidates in the recorded model comparison.

## 5. Preprocessing

The serialized model artifact contains both the classifier and
the fitted Scikit-learn preprocessor.

Input records must undergo the same feature-engineering procedure
before transformation and prediction:

1. Generate `free_so2_ratio`.
2. Exclude `quality` and `alcohol_band` from model inputs.
3. Apply the stored preprocessor.
4. Pass the transformed features to the classifier.

## 6. Known Limitations

- The dataset is relatively small after duplicate removal.
- The target distribution is imbalanced.
- Some quality classes have very few observations.
- Accuracy and balanced accuracy remain modest.
- A shallow decision tree can underfit complex relationships.
- Tree predictions can change considerably with training data
  and parameter choices.

## 7. Evaluation Caveat

The model was selected using balanced-accuracy scores recorded in
`models/results.csv`. These scores were obtained from the same
holdout test partition.

Consequently, the holdout results influenced model selection and
should not be treated as a completely independent final estimate
of production generalization performance.

An additional untouched test set or a properly designed validation
procedure is recommended before production deployment.

## 8. Artifact

Saved model artifact:

`models/best_model.pkl`

The artifact is a Joblib-serialized dictionary containing the
classifier, fitted preprocessor and model metadata.
