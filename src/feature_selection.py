"""Select the five strongest features using SelectKBest."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split

from src.feature_scaling import load_features

OUTPUT_DIR = Path("results/feature_engineering/selection")
TOP_K = 5


def select_top_features(X_train, y_train, k=TOP_K):
    """Fit SelectKBest on training data and return selected features."""

    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError("k must be a positive integer.")

    if k < 1 or k > X_train.shape[1]:
        raise ValueError(f"k must be between 1 and {X_train.shape[1]}.")

    selector = SelectKBest(score_func=f_regression, k=k)

    selector.fit(X_train, y_train)

    scores = pd.DataFrame(
        {
            "feature": X_train.columns,
            "f_score": selector.scores_,
            "p_value": selector.pvalues_,
            "selected": selector.get_support(),
        }
    )

    scores = scores.sort_values(
        "f_score",
        ascending=False,
    ).reset_index(drop=True)

    selected_features = scores.loc[scores["selected"], "feature"].tolist()

    return selector, scores, selected_features


def plot_feature_scores(scores):
    """Visualise feature scores and highlight the selected features."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ordered = scores.sort_values("f_score")

    plt.figure(figsize=(10, 6))

    plt.barh(
        ordered["feature"],
        ordered["f_score"],
    )

    plt.xlabel("F-statistic")
    plt.ylabel("Feature")
    plt.title("Feature Selection using SelectKBest")

    plt.tight_layout()

    output_path = OUTPUT_DIR / "feature_selection_scores.png"

    plt.savefig(output_path, dpi=150)
    plt.close()

    return output_path


def main():
    X, y = load_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    selector, scores, selected_features = select_top_features(
        X_train,
        y_train,
    )

    print("\nFeature scores:")
    print(scores.to_string(index=False))

    print("\nTop 5 selected features:")
    for rank, feature in enumerate(selected_features, start=1):
        score = scores.loc[scores["feature"] == feature, "f_score"].iloc[0]

        print(f"{rank}. {feature}: {score:.4f}")

    X_train_selected = selector.transform(X_train)
    X_test_selected = selector.transform(X_test)

    print("\nOriginal training shape:", X_train.shape)
    print("Selected training shape:", X_train_selected.shape)
    print("Selected test shape:", X_test_selected.shape)

    print("\nPlot saved to:", plot_feature_scores(scores))


if __name__ == "__main__":
    main()
