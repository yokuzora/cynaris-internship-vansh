"""Select the five strongest features using SelectKBest."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    chi2,
    f_classif,
    f_regression,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.feature_scaling import load_features

OUTPUT_DIR = Path("results/feature_engineering/selection")
TOP_K = 5

CLASSIFICATION_OUTPUT_DIR = Path("results/feature_scaling_selection")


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


def compare_classification_feature_selection(X_train, y_train, k=TOP_K):
    """Compare f_classif and chi2 feature-selection scores."""

    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError("k must be a positive integer.")

    if k < 1 or k > X_train.shape[1]:
        raise ValueError(f"k must be between 1 and {X_train.shape[1]}.")

    if (X_train < 0).any().any():
        raise ValueError("chi2 requires non-negative feature values.")

    # Method 1: ANOVA F-test
    f_selector = SelectKBest(score_func=f_classif, k=k)
    f_selector.fit(X_train, y_train)

    # Method 2: Chi-squared test
    chi_selector = SelectKBest(score_func=chi2, k=k)
    chi_selector.fit(X_train, y_train)

    comparison = pd.DataFrame(
        {
            "feature": X_train.columns,
            "f_classif_score": f_selector.scores_,
            "f_classif_pvalue": f_selector.pvalues_,
            "chi2_score": chi_selector.scores_,
            "chi2_pvalue": chi_selector.pvalues_,
            "f_classif_selected": f_selector.get_support(),
            "chi2_selected": chi_selector.get_support(),
        }
    )

    comparison["f_classif_rank"] = (
        comparison["f_classif_score"].rank(ascending=False, method="min").astype(int)
    )

    comparison["chi2_rank"] = (
        comparison["chi2_score"].rank(ascending=False, method="min").astype(int)
    )

    comparison = comparison.sort_values("f_classif_rank").reset_index(drop=True)

    return f_selector, chi_selector, comparison


def select_features_with_rfe(X_train, y_train, n_features=TOP_K):
    """Select features using Recursive Feature Elimination."""

    if not isinstance(n_features, int) or isinstance(n_features, bool):
        raise ValueError("n_features must be a positive integer.")

    if n_features < 1 or n_features > X_train.shape[1]:
        raise ValueError(f"n_features must be between 1 and {X_train.shape[1]}.")

    # Scale features before fitting Logistic Regression.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Logistic Regression acts as the feature-importance estimator.
    model = LogisticRegression(max_iter=2000)

    rfe = RFE(
        estimator=model,
        n_features_to_select=n_features,
        step=1,
    )

    rfe.fit(X_train_scaled, y_train)

    rankings = pd.DataFrame(
        {
            "feature": X_train.columns,
            "selected": rfe.support_,
            "ranking": rfe.ranking_,
        }
    )

    rankings = rankings.sort_values(
        "ranking",
        ascending=True,
    ).reset_index(drop=True)

    selected_features = rankings.loc[rankings["selected"], "feature"].tolist()

    eliminated_features = (
        rankings.loc[~rankings["selected"]]
        .sort_values("ranking", ascending=False)["feature"]
        .tolist()
    )

    return rfe, rankings, selected_features, eliminated_features


def main():
    X, y = load_features()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    CLASSIFICATION_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Compare f_classif and chi2
    f_selector, chi_selector, comparison = compare_classification_feature_selection(
        X_train,
        y_train,
    )

    print("\n=== SelectKBest: f_classif vs chi2 ===")
    print(comparison.to_string(index=False))

    print("\nTop 5 features using f_classif:")
    print(comparison.loc[comparison["f_classif_selected"], "feature"].tolist())

    print("\nTop 5 features using chi2:")
    print(comparison.loc[comparison["chi2_selected"], "feature"].tolist())

    comparison_path = CLASSIFICATION_OUTPUT_DIR / "feature_selection_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    # 2. RFE with Logistic Regression
    rfe, rankings, selected_features, eliminated_features = select_features_with_rfe(
        X_train,
        y_train,
    )

    print("\n=== Recursive Feature Elimination ===")
    print(rankings.to_string(index=False))

    print("\nTop 5 RFE-selected features:")
    print(selected_features)

    print("\nEliminated features:")
    print(eliminated_features)

    rankings_path = CLASSIFICATION_OUTPUT_DIR / "rfe_feature_rankings.csv"
    rankings.to_csv(rankings_path, index=False)

    # 3. Save a comparison plot
    plot_data = comparison.set_index("feature")[["f_classif_rank", "chi2_rank"]]

    ax = plot_data.plot(
        kind="bar",
        figsize=(12, 6),
    )

    ax.set_ylabel("Feature rank (1 = best)")
    ax.set_title("Feature Rankings: f_classif vs chi2")
    ax.legend(["f_classif", "chi2"])

    plt.tight_layout()

    plot_path = CLASSIFICATION_OUTPUT_DIR / "feature_selection_comparison.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print("\nSaved evidence:")
    print(comparison_path)
    print(rankings_path)
    print(plot_path)


if __name__ == "__main__":
    main()
