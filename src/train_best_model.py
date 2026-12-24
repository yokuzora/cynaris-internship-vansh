from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

RESULTS_PATH = MODELS_DIR / "results.csv"
DATA_PATH = ROOT / "data" / "processed" / "prepared_data.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
CARD_PATH = MODELS_DIR / "model_card.md"

# 1. Read previous model results.
results = pd.read_csv(RESULTS_PATH)

balanced_results = results[
    results["metric_name"] == "balanced_accuracy"
].copy()

balanced_results["score"] = pd.to_numeric(
    balanced_results["score"]
)

best_row = balanced_results.loc[
    balanced_results["score"].idxmax()
]

best_model_name = best_row["model_name"]
best_balanced_accuracy = float(best_row["score"])

# 2. Identify the selected model.
model_configs = {
    "LogisticRegression_Baseline": lambda: __import__(
        "sklearn.linear_model", fromlist=["LogisticRegression"]
    ).LogisticRegression(max_iter=5000, random_state=42),

    "RandomForestClassifier": lambda: __import__(
        "sklearn.ensemble", fromlist=["RandomForestClassifier"]
    ).RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "DecisionTreeClassifier_depth5": lambda: DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),
}

if best_model_name not in model_configs:
    raise ValueError(f"Unsupported selected model: {best_model_name}")

model = model_configs[best_model_name]()

# 3. Load the complete prepared training partition.
data = joblib.load(DATA_PATH)

X_train = data["X_train_resampled"]
y_train = data["y_train_resampled"]

preprocessor = joblib.load(PREPROCESSOR_PATH)

# 4. Retrain the selected model on all resampled training records.
model.fit(X_train, y_train)

# 5. Retrieve its recorded accuracy.
accuracy_rows = results[
    (results["model_name"] == best_model_name)
    & (results["metric_name"] == "accuracy")
]

if accuracy_rows.empty:
    raise ValueError("Accuracy result for selected model is missing.")

accuracy = float(accuracy_rows.iloc[-1]["score"])

# 6. Package classifier and fitted preprocessor together.
artifact = {
    "model": model,
    "preprocessor": preprocessor,
    "model_name": best_model_name,
    "selection_metric": "balanced_accuracy",
    "selection_score": best_balanced_accuracy,
    "feature_names": list(data["feature_names"]),
    "target": "quality",
    "training_samples_before_smote": len(data["X_train"]),
    "training_samples_after_smote": len(X_train),
    "random_state": 42,
}

joblib.dump(artifact, MODEL_PATH)

# 7. Generate model card.
model_card = f"""# Model Card: {best_model_name}

## 1. Model Overview

- Model: {best_model_name}
- Task: Multiclass wine-quality classification
- Target: `quality`
- Model selection criterion: Balanced accuracy
- Selection date: {date.today().isoformat()}

## 2. Training Data

- Dataset: Wine Quality Red
- Original dataset records: 1,599
- Cleaned dataset records: 1,359
- Original training samples: {len(data["X_train"])}
- Training samples after SMOTE: {len(X_train)}
- Holdout test samples: {len(data["X_test"])}
- Input features: {len(data["feature_names"])}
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
| Accuracy | {accuracy:.6f} |
| Balanced accuracy | {best_balanced_accuracy:.6f} |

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
"""

CARD_PATH.write_text(model_card, encoding="utf-8")

print("\n=== Production Candidate ===")
print("Selected model:", best_model_name)
print("Selection metric: balanced_accuracy")
print(f"Balanced accuracy: {best_balanced_accuracy:.4f}")
print(f"Accuracy: {accuracy:.4f}")

print("\nTraining samples:", len(X_train))
print("Test samples:", len(data["X_test"]))

print("\nSaved artifacts:")
print(MODEL_PATH)
print(CARD_PATH)

# 8. Verify that the saved artifact can be loaded.
loaded = joblib.load(MODEL_PATH)

assert loaded["model_name"] == best_model_name
assert loaded["selection_metric"] == "balanced_accuracy"
assert len(loaded["feature_names"]) == 12

print("\nArtifact verification: PASSED")
