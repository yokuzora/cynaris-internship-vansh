# Week 2 - Feature Encoding, Scaling and Feature Selection

## 1. Objective

The objective of this assignment is to understand and implement common
feature-engineering techniques used in machine-learning workflows.

The implementation covers three areas:

1. Categorical encoding using LabelEncoder, OneHotEncoder and OrdinalEncoder.
2. Numerical feature scaling and normalization using StandardScaler,
   MinMaxScaler, RobustScaler and Normalizer.
3. Feature selection using SelectKBest with f_regression, f_classif and
   chi2, along with Recursive Feature Elimination (RFE).

A synthetic categorical dataset is used for encoding demonstrations.
The Wine Quality Red dataset is used for scaling, normalization and
classification-based feature selection.

## 2. Dataset Description

### 2.1 Categorical Encoding Dataset

A synthetic dataset was created because the Wine Quality Red dataset
contains numerical input features and does not provide suitable
categorical columns for demonstrating all three encoding techniques.

The synthetic dataset contains:

- City - nominal categorical feature.
- Device - nominal categorical feature.
- Education - ordinal categorical feature.
- Purchased - binary target label.

### 2.2 Wine Quality Red Dataset

The Wine Quality Red dataset contains 1,599 records and 12 columns.

| Property | Value |
|---|---:|
| Total records | 1,599 |
| Input features | 11 |
| Target column | quality |
| Target type | Numerical |
| Training records | 1,279 |
| Testing records | 320 |

The target column, `quality`, was excluded from input features during
scaling and feature selection.

The original dataset was not modified.

## 3. Categorical Encoding

Categorical encoding converts categorical values into numerical
representations that machine-learning algorithms can process.

### 3.1 Label Encoding

Implementation: `LabelEncoder`

LabelEncoder converts categorical labels into integer values.

Observed mapping:

| Original label | Encoded value |
|---|---:|
| No | 0 |
| Yes | 1 |

**Advantages**

- Simple and compact representation.
- Useful for encoding target labels.
- Does not increase the number of columns.

**Limitations**

- Integer values can imply an artificial order.
- Generally unsuitable for nominal input features when numerical
  ordering has no meaning.

### 3.2 One-Hot Encoding

Implementation: `OneHotEncoder`

OneHotEncoder creates a separate binary column for each category.

The implementation was applied to `city` and `device`.

Observed output:

- Four city categories produced four columns.
- Three device categories produced three columns.
- Total encoded features: seven.

Each observation has one active city category and one active device
category.

**Advantages**

- Does not introduce artificial numerical ordering.
- Suitable for nominal categorical features.

**Limitations**

- Can increase dimensionality when features contain many unique categories.
- Can produce sparse, high-dimensional representations.

The implementation uses `handle_unknown="ignore"` to handle categories
that were not observed during fitting.

### 3.3 Ordinal Encoding

Implementation: `OrdinalEncoder`

Ordinal encoding assigns integer values according to a meaningful
category order.

The education feature was encoded using the following explicit order:

| Education | Encoded value |
|---|---:|
| School | 0 |
| Bachelor's | 1 |
| Master's | 2 |
| PhD | 3 |

**Advantages**

- Preserves the intended ordering.
- Uses fewer columns than one-hot encoding.

**Limitations**

- Assumes an ordered relationship between categories.
- Numerical distances between encoded categories should not automatically
  be interpreted as meaningful distances.

### 3.4 Comparison

| Technique | Appropriate use | Main limitation |
|---|---|---|
| LabelEncoder | Target labels | Can introduce artificial ordering if used on nominal inputs |
| OneHotEncoder | Nominal input features | Increased dimensionality |
| OrdinalEncoder | Ordered categorical features | Imposes an ordering |

## 4. Numerical Feature Scaling and Normalization

Feature transformations modify numerical features to make them more
suitable for machine-learning algorithms.

The Wine Quality dataset was split into training and testing sets using
an 80:20 ratio and `random_state=42`.

The implementation applies each transformation to the training data
and then applies the corresponding transformation to the testing data.
This prevents the test set from influencing the training transformation.

### 4.1 StandardScaler

StandardScaler transforms features using their mean and standard deviation.

\[
z = \frac{x-\mu}{\sigma}
\]

Where:

- \(x\) is the original value.
- \(\mu\) is the training-set mean.
- \(\sigma\) is the training-set standard deviation used by the scaler.

**Characteristics**

- Produces approximately zero-mean, unit-variance training features.
- Useful for many linear models and distance-based algorithms.
- Sensitive to outliers because mean and standard deviation are affected
  by extreme values.

### 4.2 MinMaxScaler

MinMaxScaler transforms values into a specified range, which defaults
to [0, 1].

\[
x' = \frac{x-x_{\min}}{x_{\max}-x_{\min}}
\]

**Characteristics**

- Places training-set minimum and maximum values at 0 and 1.
- Preserves the relative ordering of values.
- Sensitive to extreme values because the minimum and maximum determine
  the scaling range.
- Does not make the feature distribution uniform or normally distributed.
- Test values may fall outside [0, 1] if they exceed the training-set range.

### 4.3 RobustScaler

RobustScaler uses the median and interquartile range (IQR).

\[
x' = \frac{x-\text{Median}}{Q_3-Q_1}
\]

Where:

- \(Q_1\) is the first quartile.
- \(Q_3\) is the third quartile.
- IQR is the difference between the third and first quartiles.

**Characteristics**

- Less affected by extreme observations than mean-based scaling.
- Useful when numerical features contain outliers.
- Does not remove outliers.
- Does not guarantee that all transformed values fall within a fixed range.

### 4.4 Normalizer

Normalizer scales individual samples (rows) to unit norm rather than
scaling each feature independently.

The implementation uses the default L2 norm.

\[
x' = \frac{x}{\|x\|_2}
\]

**Characteristics**

- Normalizes each sample independently.
- Each non-zero sample has an L2 norm of 1.
- Does not use feature means or standard deviations.
- Useful when the direction of feature vectors matters, such as in text
  classification and similarity-based applications.
- Can make individual feature values difficult to interpret in their
  original units.

### 4.5 Experimental Results

The implementation generated four distribution-comparison plots:

- `alcohol_scaling.png`
- `density_scaling.png`
- `residual_sugar_scaling.png`
- `total_sulfur_dioxide_scaling.png`

Each plot contains five panels:

1. Original training distribution.
2. StandardScaler transformation.
3. MinMaxScaler transformation.
4. RobustScaler transformation.
5. Normalizer transformation.

The plots are saved in:

`results/feature_engineering/scaling/`

The implementation also prints the training-set mean, standard deviation,
minimum and maximum for each transformation.

The transformations have different purposes. StandardScaler standardizes
features, MinMaxScaler uses the training-set range, RobustScaler uses
median and IQR, and Normalizer scales individual rows.

Normalizer should be interpreted separately from feature-wise scaling
because it operates independently on each sample.

## 5. Feature Selection - Classification and RFE

The Wine Quality Red dataset was used, with `quality` treated as a
classification target.

The dataset was split into training and testing sets using an 80:20 ratio
and `random_state=42`. Feature selection methods were fitted using
training data.

### 5.1 SelectKBest with f_regression

The implementation includes a reusable `select_top_features()` helper
that uses `SelectKBest` with `f_regression`.

`f_regression` evaluates the linear relationship between individual
features and a continuous target using an F-statistic.

The main classification experiment uses `f_classif` and `chi2` instead.
No separate f_regression ranking is reported in the classification
comparison below.

### 5.2 SelectKBest with f_classif

`f_classif` uses the ANOVA F-test to evaluate the relationship between
each input feature and the target classes.

It compares variation between classes with variation within classes.

The five highest-ranked features were:

| Rank | Feature |
|---:|---|
| 1 | alcohol |
| 2 | volatile acidity |
| 3 | total sulfur dioxide |
| 4 | sulphates |
| 5 | citric acid |

### 5.3 SelectKBest with chi2

The Chi-squared statistical test evaluates the association between
non-negative feature values and target classes.

The five highest-ranked features were:

| Rank | Feature |
|---:|---|
| 1 | total sulfur dioxide |
| 2 | free sulfur dioxide |
| 3 | alcohol |
| 4 | volatile acidity |
| 5 | citric acid |

The implementation validates that input features are non-negative
before applying chi2.

### 5.4 Comparison of f_classif and chi2

The two methods produced different feature rankings.

| Feature | f_classif rank | chi2 rank |
|---|---:|---:|
| alcohol | 1 | 3 |
| volatile acidity | 2 | 4 |
| total sulfur dioxide | 3 | 1 |
| sulphates | 4 | 8 |
| citric acid | 5 | 5 |
| density | 6 | 11 |
| fixed acidity | 7 | 6 |
| chlorides | 8 | 9 |
| free sulfur dioxide | 9 | 2 |
| pH | 10 | 10 |
| residual sugar | 11 | 7 |

**Interpretation**

- `f_classif` evaluates differences in feature distributions across
  target classes using an F-statistic.
- `chi2` evaluates statistical association using observed and expected
  feature values.
- Chi-squared scores are sensitive to feature magnitudes. This is
  particularly important when applying chi2 to continuous measurements
  rather than count-based features.
- Consequently, the two methods can rank the same features differently.

### 5.5 Recursive Feature Elimination (RFE)

RFE was implemented using LogisticRegression as its estimator.

The procedure:

1. StandardScaler was fitted on the training features.
2. LogisticRegression was used to estimate feature importance.
3. RFE iteratively eliminated the least important feature.
4. The process continued until five features remained.

**Selected features**

| Feature | RFE ranking |
|---|---:|
| volatile acidity | 1 |
| chlorides | 1 |
| total sulfur dioxide | 1 |
| sulphates | 1 |
| alcohol | 1 |

**Eliminated features**

| Feature | RFE ranking |
|---|---:|
| density | 2 |
| pH | 3 |
| fixed acidity | 4 |
| free sulfur dioxide | 5 |
| residual sugar | 6 |
| citric acid | 7 |

A ranking of 1 indicates a selected feature. Higher ranking values
indicate eliminated features. The largest ranking corresponds to the
earliest elimination.

### 5.6 Experimental Evidence

The following outputs were generated:

- `feature_selection_comparison.csv` - statistical scores, p-values,
  rankings and selection results.
- `rfe_feature_rankings.csv` - selected features and RFE rankings.
- `feature_selection_comparison.png` - visual comparison of f_classif
  and chi2 rankings.

Output directory:

`results/feature_scaling_selection/`

### 5.7 Key Observations

1. Feature selection results depend on the statistical method or estimator
   used.
2. Features with strong statistical association are not necessarily the
   same features selected by a model-based elimination process.
3. RFE considers feature importance within the context of its estimator.
4. Scaling is important for coefficient-based models such as
   LogisticRegression.
5. Feature selection should be performed using training data to avoid
   information leakage from the test set.

## 6. Relationship to the Integrated Preprocessing Pipeline

This report documents the individual Week 2 exercises involving
categorical encoding, numerical scaling, normalization and feature
selection.

A separate integrated preprocessing workflow was subsequently
implemented in `preprocessing/pipeline.py`.

The integrated workflow includes:

- Dataset cleaning and duplicate removal.
- Derived feature engineering using `free_so2_ratio` and `alcohol_band`.
- Numerical imputation and standardization.
- Stratified train-test splitting.
- Training-only SMOTE resampling.
- Persistence of fitted preprocessing and prepared datasets.

The integrated workflow uses 1,359 cleaned records, with 1,087
training samples and 272 test samples.

Its results are documented separately and should not be confused with
the standalone experiments in this report.
