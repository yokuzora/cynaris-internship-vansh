from datetime import date
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "prepared_data.joblib"
MODELS_DIR = ROOT / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Load prepared data
data = joblib.load(DATA_PATH)

X_train = data["X_train_resampled"]
y_train = data["y_train_resampled"]
X_test = data["X_test"]
y_test = data["y_test"]

# Train shallow decision tree
model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluate on untouched test data
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(y_test, predictions)

print("\n=== Decision Tree Classifier ===")
print(f"Max depth: {model.get_depth()}")
print(f"Number of leaves: {model.get_n_leaves()}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Balanced accuracy: {balanced_accuracy:.4f}")

# Export human-readable rules
rules = export_text(
    model,
    feature_names=list(X_train.columns),
    decimals=3
)

rules_path = MODELS_DIR / "decision_tree_rules.txt"
rules_path.write_text(rules, encoding="utf-8")

print("\n=== Decision Tree Rules ===")
print(rules)

# Calculate feature importances
importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=True)

print("\n=== Feature Importances ===")
print(
    importance.sort_values(
        "importance", ascending=False
    ).to_string(index=False)
)

# Plot feature importances
fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    importance["feature"],
    importance["importance"]
)

ax.set_xlabel("Feature Importance")
ax.set_ylabel("Feature")
ax.set_title("Decision Tree Feature Importances (Max Depth = 5)")

fig.tight_layout()

importance_path = MODELS_DIR / "feature_importances.png"
fig.savefig(importance_path, dpi=150)
plt.close(fig)

# Append model scores
results_path = MODELS_DIR / "results.csv"
model_name = "DecisionTreeClassifier_depth5"

new_results = pd.DataFrame([
    {
        "model_name": model_name,
        "metric_name": "accuracy",
        "score": accuracy,
        "date": date.today().isoformat()
    },
    {
        "model_name": model_name,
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

    existing = existing[existing["model_name"] != model_name]
    results = pd.concat([existing, new_results], ignore_index=True)
else:
    results = new_results

results.to_csv(results_path, index=False)

print("\nSaved:")
print(rules_path)
print(importance_path)
print(results_path)

print("\n=== Updated Model Comparison ===")
print(results.to_string(index=False))
