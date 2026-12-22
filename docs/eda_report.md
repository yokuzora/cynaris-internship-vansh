# Exploratory Data Analysis — Wine Quality Dataset

## 1. Dataset Overview

The red-wine subset of the Wine Quality dataset contains 1,599 records and
12 columns: 11 physicochemical input features and one target column, `quality`.

The dataset contains no missing values. Quality scores range from 3 to 8.
Scores 5 and 6 dominate the distribution, indicating class imbalance that
should be considered during model development and evaluation.

| Quality Score | Number of Records |
|---:|---:|
| 3 | 10 |
| 4 | 53 |
| 5 | 681 |
| 6 | 638 |
| 7 | 199 |
| 8 | 18 |

A total of 240 duplicate rows were identified in the original dataset.
Duplicate handling is addressed during the subsequent data-cleaning stage.

## 2. Missing Values and Distribution Analysis

The initial inspection found zero missing values across all 12 columns.

The distribution plots show that several physicochemical measurements are
positively skewed, particularly:

| Feature | Skewness |
|---|---:|
| Chlorides | 5.680 |
| Residual sugar | 4.541 |
| Sulphates | 2.429 |
| Total sulfur dioxide | 1.516 |
| Free sulfur dioxide | 1.251 |

These distributions contain long right tails. Extreme observations should
be validated against domain expectations and source data rather than removed
automatically.

## 3. Correlation with Wine Quality

Pearson correlation analysis was used to examine linear relationships between
the numerical features and the quality target.

| Feature | Correlation with Quality |
|---|---:|
| Alcohol | +0.476 |
| Volatile acidity | -0.391 |
| Sulphates | +0.251 |
| Citric acid | +0.226 |
| Total sulfur dioxide | -0.185 |
| Density | -0.175 |

Alcohol has the strongest positive correlation with quality (approximately
0.48), while volatile acidity has the strongest negative correlation
(approximately -0.39).

These values describe statistical associations and do not establish
causation.

## 4. Correlations Between Input Features

The correlation heatmap also reveals relationships between input features.
The following pairs have absolute Pearson correlation values of at least 0.65.

| Feature Pair | Correlation |
|---|---:|
| Fixed acidity and pH | -0.683 |
| Fixed acidity and citric acid | +0.672 |
| Fixed acidity and density | +0.668 |
| Free sulfur dioxide and total sulfur dioxide | +0.668 |

These relationships may indicate overlapping information between certain
predictors. They should be considered during feature selection and model
development.

## 5. Key Findings

1. The original dataset contains 1,599 records, 11 input features and one
   target column.
2. No missing values were identified.
3. There are 240 duplicate rows in the original dataset.
4. Quality scores 5 and 6 account for most observations, while scores 3 and 8
   are relatively rare.
5. Alcohol has the strongest positive correlation with quality (+0.476),
   while volatile acidity has the strongest negative correlation (-0.391).
6. Several features are positively skewed, especially chlorides and residual
   sugar.
7. Multiple input-feature pairs show relatively strong correlations,
   suggesting potential overlap in information.

## 6. Generated Visualisations

The EDA implementation generates and saves the following visualisations:

1. `results/eda/numeric_distributions.png` — distributions of numerical
   dataset columns.
2. `results/eda/correlation_heatmap.png` — Pearson correlation heatmap.
3. `results/eda/quality_counts.png` — frequency distribution of wine-quality
   categories.

## 7. Conclusion

The exploratory analysis identified an imbalanced target distribution,
several positively skewed input features, duplicate records and correlations
among predictors.

These findings inform the subsequent preprocessing and modelling stages.
Duplicate handling, feature transformation, feature selection and appropriate
evaluation metrics are important considerations for building a reliable
classification pipeline.
