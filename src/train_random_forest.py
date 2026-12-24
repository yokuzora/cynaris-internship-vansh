from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "prepared_data.joblib"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Load the same prepared data used by the baseline.
data = joblib.load(DATA_PATH)

X_train = data["X_train_resampled"]
y_train = data["y_train_resampled"]
X_test = data["X_test"]
y_test = data["y_test"]

# Train Random Forest classifier.
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Generate predictions.
predictions = model.predict(X_test)

# Evaluate using the same metrics as the baseline.
accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(y_test, predictions)

print("\n=== Random Forest Classifier ===")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")

# Show the first five predictions.
scored_records = pd.DataFrame({
    "actual_quality": y_test.to_numpy(),
    "predicted_quality": predictions
})

print("\nFirst 5 predictions vs actual:")
print(scored_records.head().to_string(index=False))

# Save scored records.
predictions_path = DATA_DIR / "scored_records.csv"
scored_records.to_csv(predictions_path, index=False)

# Calculate and display feature importance.
feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 5 feature importances:")
print(feature_importance.head(5).to_string(index=False))

# Update model comparison results.
results_path = MODELS_DIR / "results.csv"

new_results = pd.DataFrame([
    {
        "model_name": "RandomForestClassifier",
        "metric_name": "accuracy",
        "score": accuracy,
        "date": date.today().isoformat()
    },
    {
        "model_name": "RandomForestClassifier",
        "metric_name": "balanced_accuracy",
        "score": balanced_accuracy,
        "date": date.today().isoformat()
    }
])

if results_path.exists():
    existing = pd.read_csv(results_path)
    required_columns = ["model_name", "metric_name", "score", "date"]

    if list(existing.columns) != required_columns:
        raise ValueError("Existing results.csv has an unexpected schema.")

    existing = existing[
        existing["model_name"] != "RandomForestClassifier"
    ]

    results = pd.concat([existing, new_results], ignore_index=True)
else:
    results = new_results

results.to_csv(results_path, index=False)

print("\nSaved:")
print(predictions_path)
print(results_path)

print("\n=== Model Comparison ===")
print(results.to_string(index=False))
