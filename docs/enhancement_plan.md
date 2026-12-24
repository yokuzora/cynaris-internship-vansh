# Week 3 - Model Enhancement Plan

**Project:** MLOps Capstone - Full Production Pipeline  
**Enhancement:** Automated Model Retraining Triggered by Data Drift Detection  
**Monitoring Library:** Evidently AI  
**Status:** Proposed - Pending Mentor Approval

---

## 1. Goal

Build an automated model-monitoring and retraining workflow that
detects changes in incoming data using Evidently AI and initiates
a controlled model-retraining process when significant drift occurs.

The system should:

- Establish a reference distribution from the original training data.
- Monitor incoming batches for feature distribution changes.
- Generate data-drift reports.
- Trigger a retraining request when predefined drift conditions are met.
- Train a challenger model using available labelled data.
- Compare the challenger against the current production candidate.
- Promote the challenger only when it satisfies the evaluation criteria.

The existing model must remain available if retraining fails or
the new model does not meet the acceptance criteria.

## 2. Current Model Baseline

The current production candidate is a Decision Tree classifier
with `max_depth=5`.

Its recorded evaluation metrics are:

| Metric | Current Score |
|---|---:|
| Accuracy | 0.338235 |
| Balanced accuracy | 0.349846 |

The model was trained using 2,766 SMOTE-resampled training samples
and evaluated against a separate 272-sample holdout partition.

These scores are provisional reference values because the same
holdout partition was used to compare and select the candidate models.

A new independent labelled validation dataset will be required. The current Wine Quality dataset has no timestamp column. Chronological validation will only be possible when incoming batches have reliable timestamps. Until then, use a separately held-out labelled validation set.

## 3. Proposed Technique

### 3.1 Data Drift Detection

Use Evidently AI's `DataDriftPreset` to compare incoming data
against a reference dataset.

The current documented API supports:

- `Report`
- `DataDriftPreset`
- Reference-versus-current dataset comparisons
- HTML and JSON report exports

Initial monitoring configuration:

| Parameter | Proposed Value |
|---|---|
| Drift library | Evidently AI |
| Drift preset | DataDriftPreset |
| Initial drift-share threshold | 0.50 |
| Minimum monitoring batch | 100 records |
| Consecutive drift checks | 2 |
| Monitoring frequency | On arrival of a valid batch |

The 0.50 drift-share threshold represents 50% of monitored
columns. This is an initial configuration and must be validated
through experiments before production use.

The drift report will monitor the 12 numerical model input features,
including `free_so2_ratio`.

The target column `quality` and the excluded `alcohol_band`
feature will not be included in the model-input drift comparison.

### 3.2 Reference and Current Datasets

**Reference dataset**

The reference distribution will be generated from the original
training partition before scaling.

It will be persisted separately so that future monitoring runs
compare incoming raw feature values against the same reference
schema.

**Current dataset**

Incoming feature batches will be loaded from:

`data/incoming_batches/`

Each batch must follow the expected feature schema and undergo
the same feature-engineering procedure before drift evaluation.

No live production data source is currently available.

For initial implementation and testing, controlled simulated
batches will be used. Simulated drift must be clearly identified
and must not be presented as genuine production drift.

### 3.3 Retraining Trigger

The monitoring workflow will follow this sequence:

1. Receive a new feature batch.
2. Validate its schema, row count and numerical values.
3. Compare its feature distributions against the reference dataset.
4. Generate an Evidently data-drift report.
5. Check whether the configured drift threshold is exceeded.
6. Confirm that drift persists across two consecutive valid checks.
7. Generate a retraining request if the trigger conditions are met.
8. Check whether verified target labels are available.
9. Start retraining only when sufficient labelled data is available.

An unlabeled batch may trigger a monitoring alert, but it must not
be used as labelled training data.

### 3.4 Controlled Model Retraining

When retraining is authorized:

- Combine approved new labelled data with the existing training data.
- Apply the established cleaning and feature-engineering workflow.
- Fit preprocessing transformations using training data only.
- Apply SMOTE exclusively to the training partition.
- Train a new challenger model.
- Evaluate it on an independent labelled validation partition. Use chronological separation only when trustworthy timestamps are available.
- Compare its metrics against the existing candidate.
- Promote it only when the acceptance criteria are satisfied.

The existing model must never be overwritten before the challenger
passes validation.

## 4. Expected Metric Improvement

The enhancement aims to improve model adaptability when incoming
data distributions change.

The initial performance targets are:

| Metric | Current Reference | Target |
|---|---:|---:|
| Balanced accuracy | 0.3498 | At least 0.3700 |
| Accuracy | 0.3382 | At least 0.3382 |

This represents a target improvement of approximately 0.02
absolute balanced accuracy while maintaining the current accuracy.

These targets are hypotheses, not guaranteed outcomes.

Drift detection alone does not establish that model performance
has declined. The retrained candidate must demonstrate improvement
on an independent labelled validation dataset.

If the challenger fails the acceptance criteria, the existing
model remains the selected candidate.

## 5. Files to Be Created or Modified

| File | Planned Change |
|---|---|
| `requirements.txt` | Add Evidently AI with a tested, pinned version |
| `preprocessing/pipeline.py` | Persist raw training reference features |
| `src/monitor_data_drift.py` | Implement Evidently-based drift monitoring |
| `src/retrain_on_drift.py` | Implement the guarded retraining trigger |
| `src/train_best_model.py` | Extend candidate training and artifact handling |
| `models/model_card.md` | Record model version and training-data information |
| `tests/test_drift_monitoring.py` | Test drift detection and threshold behaviour |
| `tests/test_retraining_trigger.py` | Test retraining conditions and safeguards |

Additional runtime directories:

- `data/incoming_batches/` - incoming feature batches.
- `reports/drift/` - generated drift reports.
- `models/candidates/` - newly trained challenger models.

The existing `models/best_model.pkl` remains the current candidate
until a replacement has passed validation.

## 6. Required Libraries and Data Sources

### New Library

**Evidently AI**

Purpose:

- Detect feature distribution drift.
- Generate data-drift reports.
- Evaluate monitoring conditions.

The exact compatible version will be pinned in `requirements.txt`
after installation and testing in the existing project environment.

### Existing Libraries

- Pandas - tabular data manipulation.
- NumPy - numerical operations.
- Scikit-learn - preprocessing and model training.
- Joblib - model serialization.
- Pytest - automated testing.

### Data Sources

No additional external dataset is required for the initial prototype.

The existing Wine Quality Red dataset will be used to create
the reference data.

Controlled simulated batches will be used to validate drift
detection until actual incoming production data becomes available.

Future retraining requires verified labels for incoming records.

## 7. Implementation Breakdown

The enhancement is divided into three independently testable subtasks.

### Subtask 1: Reference Data and Monitoring Setup

**Estimated time: 1.5 hours**

- Persist raw training reference features.
- Define the expected feature schema.
- Add Evidently AI to project dependencies.
- Configure the DataDriftPreset.
- Generate and save an initial drift report.

**Expected output:** Reference dataset and a working Evidently
drift-monitoring report.

### Subtask 2: Drift Detection and Trigger Logic

**Estimated time: 1.5 hours**

- Implement incoming-batch validation.
- Compare current batches against reference data.
- Implement the configured drift threshold.
- Add consecutive-check safeguards.
- Record drift results and retraining requests.
- Test stable and artificially drifted datasets.

**Expected output:** A working drift-monitoring and retraining-trigger
component.

### Subtask 3: Guarded Retraining and Model Evaluation

**Estimated time: 1.5 hours**

- Implement the retraining workflow for labelled data.
- Train challenger models.
- Evaluate candidates using balanced accuracy and accuracy.
- Implement model-promotion criteria.
- Preserve the existing candidate when evaluation fails.
- Add automated tests for the retraining workflow.

**Expected output:** A controlled retraining workflow with
candidate evaluation and model-promotion safeguards.

## 8. Acceptance Criteria

The enhancement will be considered successful when:

1. The system maintains a reproducible reference feature dataset.
2. Evidently generates a data-drift report for valid incoming batches.
3. Stable data does not incorrectly trigger retraining.
4. Sufficient simulated drift triggers a retraining request.
5. Invalid or undersized batches are rejected.
6. Unlabeled data cannot enter the supervised retraining workflow.
7. A challenger model can be trained and evaluated.
8. Model promotion follows the defined performance criteria.
9. A failed challenger does not overwrite the current model.
10. Automated tests cover monitoring, triggering and promotion logic.

## 9. Risks and Limitations

- Data drift does not necessarily mean predictive performance has declined.
- Statistical drift checks may produce false positives.
- Small batches can create unstable drift measurements.
- New labelled data may not be immediately available.
- Retraining on poor-quality or unrepresentative data can reduce performance.
- The current dataset is relatively small and imbalanced.
- The existing holdout scores are not an independent benchmark after model selection.

These risks will be addressed through batch validation,
configurable thresholds, labelled-data requirements and
challenger-model evaluation.

## 10. Expected Outcome

The proposed enhancement will extend the current MLOps pipeline
from a one-time preprocessing and training workflow into a
monitoring-driven model lifecycle.

The system will detect changes in incoming feature distributions,
request retraining when defined conditions are satisfied, evaluate
new model candidates and protect the current model from unsuccessful
replacements.

Implementation will begin only after mentor approval of this plan.

## 11. References

- Evidently Data Drift Preset API:
  https://evidentlyai.github.io/evidently/api-reference/main/evidently/presets.html

- Evidently Report API:
  https://evidentlyai.github.io/evidently/api-reference/main/evidently/core/report.html

- Evidently Machine Learning Quickstart:
  https://docs.evidentlyai.com/quickstart_ml

