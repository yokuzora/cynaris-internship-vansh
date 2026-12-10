# Exploratory Data Analysis — Wine Quality Dataset

## EDA Narrative

The wine dataset contains 1,599 records and 12 columns: 11 physicochemical measurements and one quality score. All columns have 1,599 non-null values, so no missing values are reported. Quality scores range from 3 to 8, with scores 5 and 6 dominating; few wines receive extreme scores. This class imbalance should be considered when building and evaluating a predictive model.

The distributions show that several measurements are right-skewed, particularly residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide and sulphates. Their long tails and extreme values warrant validation against domain expectations and source data; they should not be removed automatically. Alcohol is moderately positively correlated with quality (approximately 0.48), while volatile acidity has the strongest negative relationship (approximately -0.39). Sulphates and citric acid show weaker positive relationships. These are associations, not evidence of causation.

Some predictor pairs are correlated: fixed acidity with citric acid, and free sulfur dioxide with total sulfur dioxide, both around 0.67. This may indicate overlapping information and should be considered during feature selection. Earlier inspection also identified 240 duplicate rows, which should be reviewed and handled consistently. Further work should validate extreme observations, document duplicate handling, examine class imbalance, and assess relationships using statistical and machine-learning methods.

## Key Findings

- Records: 1,599
- Features: 11
- Target: Quality
- Missing values: 0
- Duplicate records identified earlier: 240
- Strongest positive quality correlation: Alcohol (0.48)
- Strongest negative quality correlation: Volatile acidity (-0.39)

## Generated Visualisations

1. `results/eda/numeric_distributions.png`
2. `results/eda/correlation_heatmap.png`
3. `results/eda/quality_counts.png`
