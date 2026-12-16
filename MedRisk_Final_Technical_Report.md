# MedRisk v1.0
## Synthetic Clinical Dataset for Diabetes Risk Prediction

**Project type:** Data Science and Machine Learning  
**Dataset version:** 1.0.0  
**Dataset size:** 20,000 records × 30 columns  
**Target variable:** `diabetes_status`  
**Observed positive class:** 20.28%  
**Random seed:** 42  
**Status:** Finalized for synthetic dataset version 1.0 — experimental results reproduced and internal validation passed.

---

# 1. Executive Summary

MedRisk v1.0 is a synthetic healthcare-oriented Data Science project developed to explore diabetes risk prediction using demographic, lifestyle, anthropometric, medical-history, and laboratory-related variables.

The project covers the complete machine learning workflow, including synthetic data generation, data quality validation, exploratory data analysis, feature engineering, model development, threshold optimization, feature importance analysis, subgroup evaluation, probability calibration, and technical documentation.

A synthetic dataset containing 20,000 records and 30 columns was generated using a fixed random seed. The observed positive class prevalence was 20.28%.

Two feature configurations were developed:

- **Model A:** Uses demographic, lifestyle, anthropometric, and medical-history information without laboratory measurements.
- **Model B:** Uses Model A features together with laboratory measurements.

Four baseline models were evaluated:

1. A1 — Logistic Regression using Model A features.
2. A2 — Random Forest using Model A features.
3. B1 — Logistic Regression using Model B features.
4. B2 — Random Forest using Model B features.

Model B achieved substantially higher predictive performance than Model A. However, laboratory measurements in this synthetic dataset were generated downstream of latent metabolic risk and the target-generation process. Consequently, the strong Model B results must not be interpreted as evidence of real-world clinical predictive performance.

Probability recalibration improved Brier scores and log loss for both logistic regression models on the held-out synthetic test set.

The dataset passed all 24 programmed validation checks, and all 11 automated dataset tests passed.

The project demonstrates a reproducible experimental machine learning workflow. It is not a clinically validated diagnostic or screening system.

# 2. Project Objectives

The primary objectives were:

1. Develop a reproducible synthetic dataset representing diabetes-related risk factors.
2. Implement a configurable dataset-generation pipeline.
3. Establish automated data quality and schema validation.
4. Perform exploratory data analysis to understand distributions, relationships, and missingness.
5. Develop baseline classification models using two different feature configurations.
6. Compare Logistic Regression and Random Forest models.
7. Evaluate classification performance using multiple metrics.
8. Optimize classification thresholds using validation data.
9. Inspect feature contributions using permutation importance.
10. Examine performance across demographic subgroups.
11. Evaluate probability calibration and apply sigmoid recalibration.
12. Document limitations, responsible use, and reproducibility requirements.

# 3. Dataset Overview

## 3.1 Dataset Specifications

| Attribute | Description |
|---|---|
| Dataset name | MedRisk Synthetic Diabetes Risk Dataset |
| Version | 1.0.0 |
| Records | 20,000 |
| Columns | 30 |
| Target | `diabetes_status` |
| Target type | Binary classification |
| Positive class | 20.28% |
| Negative class | 79.72% |
| Random seed | 42 |
| Data type | Entirely synthetic |
| Population design | International synthetic population |

The dataset was designed to contain demographic, lifestyle, anthropometric, medical-history, and laboratory-related variables.

All records and target labels are artificially generated. No real patient records are represented.

## 3.2 Target Variable

The target variable is:

`diabetes_status`

It is encoded as:

- 0 — Synthetic negative class.
- 1 — Synthetic positive class.

The target was generated probabilistically using latent risk and non-laboratory risk factors.

It was not generated using diagnostic HbA1c or fasting-glucose thresholds.

The observed positive class rate was 20.28%, close to the 20% design target.

This prevalence is a synthetic generation choice, not an estimate of diabetes prevalence in any real population.

## 3.3 Feature Categories

The dataset includes the following categories.

**Demographic variables**
- Age
- Sex
- Region

**Anthropometric and clinical measurements**
- BMI
- Waist circumference
- Systolic blood pressure
- Diastolic blood pressure

**Lifestyle variables**
- Physical activity
- Diet quality
- Smoking status
- Alcohol frequency
- Sedentary hours
- Sugary drinks per week
- Sleep hours

**Medical-history variables**
- Family history
- Hypertension history
- Cardiovascular history
- Gestational diabetes history
- PCOS history

**Laboratory variables**
- HbA1c
- Fasting glucose
- Two-hour OGTT
- Total cholesterol
- HDL
- LDL
- Triglycerides
- Creatinine

**Additional fields**
- Patient identifier
- Synthetic metabolic risk score
- Target variable

## 3.4 Structural Missingness

Two variables have sex-specific structural missingness:

- `gestational_diabetes_history`
- `pcos_history`

These variables are not applicable to male records in this synthetic dataset.

Their missing values are structural rather than ordinary missing observations.

During modeling, the missing values were represented as a separate category, `Not applicable`, to preserve the distinction between a negative history and a non-applicable record.

# 4. Synthetic Data Generation Methodology

The dataset was generated programmatically using Python.

The generation process used a fixed random seed to support reproducibility.

The synthetic target was generated probabilistically from latent risk using non-laboratory risk factors.

Clinical measurements were generated downstream of latent metabolic burden and the target-generation process.

This design creates relationships between the target and certain laboratory variables. It is useful for demonstrating modeling and evaluation workflows, but it introduces an important limitation when interpreting Model B.

## 4.1 Missingness Generation

Missing values were introduced using configured column-specific probabilities.

The missingness mechanism was independently randomized according to the configured probabilities.

It was not designed to represent a validated real-world clinical missingness mechanism.

The generator records configured missingness probabilities in:

`metadata/generation_metadata.json`

Realized missingness rates are recorded in:

`reports/validation_report.json`

Configured probabilities and observed missingness rates are not expected to be identical in a finite dataset.

## 4.2 Generation Metadata

The generation metadata records:

- Dataset name and version.
- Random seed.
- Number of records and columns.
- Target prevalence design.
- Observed target prevalence.
- Generation intercept.
- Configured missingness probabilities.
- Model A and Model B feature definitions.
- Features excluded from model inputs.
- Synthetic-use disclaimer.

The metadata supports transparent documentation of the dataset-generation configuration.

# 5. Data Quality Validation

A dedicated validation script was developed:

`src/validation/validate_dataset.py`

The validation process checks dataset dimensions, schema, identifier uniqueness, target validity, numerical ranges, categorical values, structural missingness, missingness bounds, and selected feature relationships.

## 5.1 Validation Results

**Overall result: 24/24 checks passed.**

| Validation check | Result |
|---|---|
| Exact row count | Passed |
| Exact column count | Passed |
| Column schema and order | Passed |
| Unique patient IDs | Passed |
| No exact duplicate rows | Passed |
| Binary target validation | Passed |
| Target prevalence range | Passed |
| Age range | Passed |
| BMI range | Passed |
| Waist circumference range | Passed |
| Systolic BP range | Passed |
| Diastolic BP range | Passed |
| HbA1c range | Passed |
| Fasting glucose range | Passed |
| OGTT range | Passed |
| HDL range | Passed |
| LDL range | Passed |
| Triglyceride range | Passed |
| Creatinine range | Passed |
| Gestational history structural missingness | Passed |
| PCOS history structural missingness | Passed |
| Missingness presence and bounds | Passed |
| BMI-waist correlation | Passed |
| Glycemic measurement correlation | Passed |

## 5.2 Important Validation Statistics

| Metric | Observed result |
|---|---:|
| Total records | 20,000 |
| Total columns | 30 |
| Unique patient IDs | 20,000 |
| Duplicate records | 0 |
| Target prevalence | 20.28% |
| BMI-waist Pearson correlation | 0.833 |
| Glycemic measurement Pearson correlation | 0.675 |
| Maximum non-structural missingness | 12.35% |

The maximum non-structural missingness occurred in `ogtt_2hr`.

Structural missingness in the two sex-specific history fields was excluded from the non-structural missingness bound.

## 5.3 Automated Tests

Automated tests were implemented using pytest.

The test suite contains 11 tests covering:

1. Dataset structure.
2. Duplicate records.
3. Target prevalence.
4. Sex-specific missingness.
5. Numerical ranges.
6. Categorical values.
7. Binary columns.
8. Model feature definitions.
9. Model feature existence.
10. Missingness columns.
11. Generator reproducibility.

**Latest test result: 11 passed in 2.15 seconds.**

These tests validate dataset construction and generation rules. They do not independently validate clinical assumptions or model generalization.

# 6. Exploratory Data Analysis

Exploratory Data Analysis was performed to examine the generated dataset and understand its statistical characteristics.

The analysis focused on:

- Target distribution.
- Demographic distribution.
- Regional distribution.
- BMI and anthropometric relationships.
- Lifestyle-related patterns.
- Medical-history variables.
- Laboratory measurements.
- Missingness distribution.
- Relationships between predictors and the target.

## 6.1 Target Distribution

The dataset contains an observed positive class rate of 20.28%.

The remaining 79.72% of records belong to the synthetic negative class.

This represents an imbalanced binary classification problem.

Consequently, accuracy alone is insufficient to evaluate the models.

Precision, recall, F1-score, ROC-AUC, and PR-AUC were also considered.

## 6.2 Correlation Analysis

Two important relationships were confirmed during validation:

- BMI and waist circumference: Pearson correlation of 0.833.
- Glycemic measurements: Pearson correlation of 0.675.

These relationships are consistent with the intended synthetic data-generation design.

Correlation does not establish causation.

## 6.3 Missingness Analysis

Missingness was concentrated in selected lifestyle, anthropometric, and laboratory measurements.

The largest observed non-structural missingness rate was 12.355% for two-hour OGTT.

Other notable observed rates included:

| Feature | Missingness |
|---|---:|
| HbA1c | 7.62% |
| Fasting glucose | 5.47% |
| Triglycerides | 5.41% |
| Total cholesterol | 4.50% |
| LDL | 4.43% |
| HDL | 4.21% |
| Creatinine | 3.57% |
| Waist circumference | 3.395% |
| Sleep hours | 2.64% |
| Physical activity | 2.46% |
| Diet quality | 1.92% |

These rates describe the generated dataset, not clinical missingness patterns in real healthcare systems.

# 7. Feature Engineering and Model Configurations

Two feature configurations were established to compare models using different information availability.

## 7.1 Model A — Non-Laboratory Features

Model A includes demographic, lifestyle, anthropometric, and medical-history variables.

Its purpose is to evaluate prediction using non-laboratory information.

## 7.2 Model B — Laboratory-Enhanced Features

Model B includes all Model A features and eight additional laboratory measurements.

These include HbA1c, fasting glucose, OGTT, lipid measurements, and creatinine.

## 7.3 Leakage Prevention

The following columns were excluded from model inputs:

- `patient_id`
- `metabolic_risk_score`
- `diabetes_status`

The patient identifier is not a predictive clinical feature.

The synthetic metabolic risk score is derived from latent risk and could expose information used in target generation.

The target is the prediction label and must never be included as an input feature.

The feature definitions were centralized in:

`src/modeling/feature_config.py`

This helps maintain consistent feature selection across modeling scripts.

# 8. Model Development Methodology

Four baseline classification models were developed.

| Model | Algorithm | Feature configuration |
|---|---|---|
| A1 | Logistic Regression | Model A |
| A2 | Random Forest | Model A |
| B1 | Logistic Regression | Model B |
| B2 | Random Forest | Model B |

## 8.1 Data Splitting

The original dataset was divided using stratified train-test splitting.

| Dataset portion | Records |
|---|---:|
| Training | 16,000 |
| Testing | 4,000 |
| Total | 20,000 |

The split used:

- Test size: 20%.
- Random state: 42.
- Stratification: `diabetes_status`.

The training and test target prevalence values were approximately 20.28% and 20.275%, respectively.

## 8.2 Preprocessing

The modeling pipeline included:

**Numerical variables**
- Median imputation.
- Feature scaling for Logistic Regression.

**Categorical variables**
- Most-frequent imputation.
- One-hot encoding.
- Unknown category handling.

Structural missingness was converted to the `Not applicable` category before preprocessing.

Preprocessing was fitted within the modeling pipeline to avoid fitting imputation and encoding parameters using test data.

# 9. Baseline Model Evaluation

The models were evaluated on the held-out test set.

Metrics included:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC.

## 9.1 Baseline Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| A1 Logistic | 0.7085 | 0.3822 | 0.7102 | 0.4970 | 0.7848 | 0.5133 |
| A2 Random Forest | 0.8140 | 0.5727 | 0.3255 | 0.4151 | 0.7694 | 0.4864 |
| B1 Logistic | 0.9135 | 0.7309 | 0.9075 | 0.8097 | 0.9739 | 0.9238 |
| B2 Random Forest | 0.9348 | 0.8429 | 0.8335 | 0.8382 | 0.9701 | 0.9091 |

## 9.2 Baseline Interpretation

Among Model A configurations, Logistic Regression achieved higher recall and F1-score than Random Forest.

Random Forest achieved higher accuracy and precision but lower recall.

Among Model B configurations, Random Forest achieved the highest baseline accuracy, precision, and F1-score.

Logistic Regression achieved slightly higher ROC-AUC and PR-AUC.

The large performance difference between Model A and Model B is expected given the synthetic generation process.

Laboratory measurements were generated downstream of latent metabolic burden and target generation. This creates strong predictive associations that may not exist to the same degree in real-world prospective screening data.

Therefore, Model B's performance is primarily an experimental demonstration of the value of additional synthetic information, not evidence of clinical effectiveness.

# 10. Classification Threshold Optimization

Default classification thresholds may not provide the desired precision-recall balance.

Threshold optimization was performed to explore alternative operating points.

## 10.1 Methodology

The original training set was further divided into training and validation portions using stratified splitting.

The validation split used:

- Validation size: 20% of the original training set.
- Random state: 21.
- Stratification: target variable.

Thresholds were evaluated from 0.10 to 0.90 in increments of 0.02.

The selected threshold maximized validation F1-score.

For ties, the lower threshold was selected through deterministic sorting.

The untouched test set was used for final evaluation.

## 10.2 Selected Thresholds

| Model | Selected threshold |
|---|---:|
| A1 Logistic | 0.56 |
| A2 Random Forest | 0.26 |
| B1 Logistic | 0.74 |
| B2 Random Forest | 0.46 |

## 10.3 Threshold-Tuned Test Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| A1 Logistic | 0.7490 | 0.4203 | 0.6276 | 0.5035 | 0.7848 | 0.5133 |
| A2 Random Forest | 0.6790 | 0.3581 | 0.7361 | 0.4818 | 0.7694 | 0.4864 |
| B1 Logistic | 0.9353 | 0.8350 | 0.8483 | 0.8416 | 0.9739 | 0.9238 |
| B2 Random Forest | 0.9340 | 0.8244 | 0.8570 | 0.8404 | 0.9701 | 0.9091 |

## 10.4 Confusion Matrices

The following results use the threshold-selected test predictions.

**A1 Logistic Regression**

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 2,487 | 702 |
| Actual positive | 302 | 509 |

**A2 Random Forest**

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 2,119 | 1,070 |
| Actual positive | 214 | 597 |

**B1 Logistic Regression**

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 3,053 | 136 |
| Actual positive | 123 | 688 |

**B2 Random Forest**

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 3,041 | 148 |
| Actual positive | 116 | 695 |

## 10.5 Threshold Interpretation

Threshold selection changed the precision-recall balance.

For Model A, the lower Random Forest threshold increased recall but also increased false positives.

For Model B, both logistic regression and random forest achieved F1-scores around 0.84.

Threshold optimization does not improve the underlying ranking performance measured by ROC-AUC or PR-AUC. It changes the operating point used to convert predicted probabilities into class labels.

The thresholds were selected by maximizing F1-score, not through clinical or operational cost analysis.

They should not be interpreted as approved medical decision thresholds.

# 11. Feature Importance Analysis

Permutation importance was used to estimate the contribution of individual features to model predictive performance.

The evaluation metric was average precision.

Configuration:

- Scoring: `average_precision`
- Repeats: 5
- Random state: 42

Importance values represent the reduction in model performance when a feature is permuted.

They do not establish causal relationships.

## 11.1 Model A Feature Importance

| Feature | Mean importance | Standard deviation |
|---|---:|---:|
| BMI | 0.139006 | 0.009973 |
| Age | 0.100184 | 0.004784 |
| Family history | 0.034610 | 0.003696 |
| Physical activity | 0.020889 | 0.004952 |
| Waist circumference | 0.013213 | 0.003594 |
| Sedentary hours | 0.010806 | 0.001593 |
| Sleep hours | 0.006608 | 0.001131 |
| Diet quality | 0.004196 | 0.002943 |
| Hypertension history | 0.003608 | 0.001956 |
| Gestational diabetes history | 0.003303 | 0.001564 |

BMI and age were the strongest contributors to Model A predictive performance.

Family history and physical activity also contributed meaningfully.

## 11.2 Model B Feature Importance

| Feature | Mean importance | Standard deviation |
|---|---:|---:|
| HbA1c | 0.268559 | 0.007402 |
| OGTT | 0.159918 | 0.005328 |
| Fasting glucose | 0.147724 | 0.003552 |
| BMI | 0.014655 | 0.000945 |
| Age | 0.004672 | 0.001259 |
| Family history | 0.002327 | 0.000341 |
| Sex | 0.000472 | 0.000130 |
| Waist circumference | 0.000415 | 0.000075 |
| Region | 0.000412 | 0.000426 |
| Diet quality | 0.000402 | 0.000429 |

## 11.3 Interpretation

Model A relied primarily on BMI and age, followed by family history and physical activity.

Model B relied heavily on glycemic laboratory measurements.

The laboratory variables dominate Model B because of their relationship with the synthetic target-generation process.

Very small importance values should be interpreted cautiously. Correlated features can share predictive information, and small permutation scores may reflect noise.

Permutation importance measures predictive contribution within this experiment. It does not show that a feature causes diabetes.

# 12. Subgroup Performance Analysis

Subgroup analysis was conducted to examine differences in model performance across sex, region, and age groups.

The analysis used the held-out test set and the selected thresholds:

- Model A: 0.56.
- Model B: 0.74.

Groups with fewer than 20 records were excluded.

No confidence intervals were calculated.

These results are descriptive analysis of a synthetic dataset, not evidence of clinical fairness or real-world demographic performance.

## 12.1 Sex-Based Performance

### Model A

| Group | N | Actual prevalence | Predicted positive rate | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Female | 2,014 | 0.1976 | 0.3118 | 0.7488 | 0.4140 | 0.6533 | 0.5068 |
| Male | 1,986 | 0.2080 | 0.2936 | 0.7492 | 0.4271 | 0.6029 | 0.5000 |

### Model B

| Group | N | Actual prevalence | Predicted positive rate | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Female | 2,014 | 0.1976 | 0.2046 | 0.9285 | 0.8083 | 0.8367 | 0.8222 |
| Male | 1,986 | 0.2080 | 0.2075 | 0.9421 | 0.8617 | 0.8596 | 0.8606 |

The sex-based results show differences in precision and recall between the groups.

Model B achieved stronger results across both groups, but its synthetic laboratory dependency limits real-world interpretation.

## 12.2 Region-Based Performance

### Model A

| Region | N | Prevalence | Predicted positive rate | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| East Asia | 489 | 0.1718 | 0.2577 | 0.7791 | 0.4048 | 0.6071 | 0.4857 |
| Europe | 620 | 0.2032 | 0.3355 | 0.7194 | 0.3846 | 0.6349 | 0.4790 |
| Latin America/Caribbean | 332 | 0.2651 | 0.4247 | 0.7259 | 0.4894 | 0.7841 | 0.6026 |
| MENA | 357 | 0.2101 | 0.2353 | 0.7731 | 0.4643 | 0.5200 | 0.4906 |
| North America | 385 | 0.1844 | 0.2597 | 0.7429 | 0.3600 | 0.5070 | 0.4211 |
| Oceania | 174 | 0.2414 | 0.3103 | 0.7471 | 0.4815 | 0.6190 | 0.5417 |
| South Asia | 724 | 0.2058 | 0.2928 | 0.7611 | 0.4434 | 0.6309 | 0.5208 |
| Southeast Asia | 420 | 0.1905 | 0.3262 | 0.7214 | 0.3650 | 0.6250 | 0.4608 |
| Sub-Saharan Africa | 499 | 0.1924 | 0.2986 | 0.7655 | 0.4295 | 0.6667 | 0.5224 |

### Model B

| Region | N | Prevalence | Predicted positive rate | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| East Asia | 489 | 0.1718 | 0.1636 | 0.9591 | 0.9000 | 0.8571 | 0.8780 |
| Europe | 620 | 0.2032 | 0.2016 | 0.9306 | 0.8320 | 0.8254 | 0.8287 |
| Latin America/Caribbean | 332 | 0.2651 | 0.2801 | 0.9006 | 0.7957 | 0.8409 | 0.8177 |
| MENA | 357 | 0.2101 | 0.2185 | 0.9300 | 0.8205 | 0.8533 | 0.8366 |
| North America | 385 | 0.1844 | 0.1870 | 0.9091 | 0.7500 | 0.7606 | 0.7552 |
| Oceania | 174 | 0.2414 | 0.2126 | 0.9483 | 0.9459 | 0.8333 | 0.8861 |
| South Asia | 724 | 0.2058 | 0.2086 | 0.9475 | 0.8676 | 0.8792 | 0.8733 |
| Southeast Asia | 420 | 0.1905 | 0.2119 | 0.9357 | 0.7978 | 0.8875 | 0.8402 |
| Sub-Saharan Africa | 499 | 0.1924 | 0.1984 | 0.9419 | 0.8384 | 0.8646 | 0.8513 |

Regional performance varies across groups.

The smallest regional sample is Oceania, with 174 records. Its metrics should therefore be interpreted with additional caution.

The regional differences are descriptive results of the synthetic population design and should not be generalized to real populations.

## 12.3 Age-Based Performance

### Model A

| Age group | N | Prevalence | Predicted positive rate | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Under 30 | 396 | 0.0884 | 0.0202 | 0.9015 | 0.2500 | 0.0571 | 0.0930 |
| 30–39 | 896 | 0.1016 | 0.1038 | 0.8661 | 0.3441 | 0.3516 | 0.3478 |
| 40–49 | 1,080 | 0.1787 | 0.2361 | 0.7500 | 0.3490 | 0.4611 | 0.3973 |
| 50–59 | 897 | 0.2687 | 0.4627 | 0.6678 | 0.4313 | 0.7427 | 0.5457 |
| 60+ | 731 | 0.3434 | 0.6019 | 0.6211 | 0.4705 | 0.8247 | 0.5991 |

### Model B

| Age group | N | Prevalence | Predicted positive rate | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Under 30 | 396 | 0.0884 | 0.0758 | 0.9621 | 0.8333 | 0.7143 | 0.7692 |
| 30–39 | 896 | 0.1016 | 0.0982 | 0.9565 | 0.7955 | 0.7692 | 0.7821 |
| 40–49 | 1,080 | 0.1787 | 0.1815 | 0.9472 | 0.8469 | 0.8601 | 0.8535 |
| 50–59 | 897 | 0.2687 | 0.2787 | 0.9097 | 0.8200 | 0.8506 | 0.8350 |
| 60+ | 731 | 0.3434 | 0.3557 | 0.9083 | 0.8538 | 0.8845 | 0.8689 |

Model A performed poorly in recall for the under-30 group.

For older groups, Model A's predicted positive rate exceeded the actual synthetic prevalence.

Model B showed more consistent subgroup metrics, but this result is strongly influenced by the synthetic laboratory-generation design.

A proper real-world subgroup evaluation would require representative external data, uncertainty estimates, and clinically meaningful fairness criteria.

# 13. Probability Calibration

Classification metrics measure aspects of predictive performance, but they do not fully establish whether predicted probabilities correspond to observed event frequencies.

Probability calibration was evaluated for the A1 and B1 Logistic Regression models.

## 13.1 Calibration Method

The Brier score and log loss were used to assess probability quality.

Sigmoid calibration was performed using:

`CalibratedClassifierCV`

Configuration:

- Calibration method: sigmoid.
- Cross-validation folds: 5.
- Training data: original training partition only.
- Test data: untouched held-out test partition.

The calibration procedure used cross-validation within the training data.

The held-out test data were reserved for final evaluation.

## 13.2 Original Calibration Results

| Model | Brier score | Log loss |
|---|---:|---:|
| A1 Logistic | 0.188668 | 0.556396 |
| B1 Logistic | 0.063030 | 0.212149 |

## 13.3 Recalibrated Results

| Model | Original Brier | Calibrated Brier | Original log loss | Calibrated log loss |
|---|---:|---:|---:|---:|
| A1 Logistic | 0.188668 | 0.130217 | 0.556396 | 0.413141 |
| B1 Logistic | 0.063030 | 0.046816 | 0.212149 | 0.158600 |

## 13.4 Interpretation

Sigmoid recalibration improved both probability metrics for A1 and B1.

For A1:
- Brier score decreased by approximately 31.0%.
- Log loss decreased by approximately 25.7%.

For B1:
- Brier score decreased by approximately 25.7%.
- Log loss decreased by approximately 25.2%.

The results indicate improved probability calibration on the held-out synthetic test set.

They do not establish that the resulting probabilities are reliable for real-world clinical use.

The calibrated models are separate artifacts from the original threshold-tuned models.

The thresholds selected before recalibration should not automatically be reused for classification with the calibrated models. If calibrated probabilities are used for hard classifications, the threshold should be selected again using appropriate validation data.

# 14. Key Findings

The following findings summarize the experiments.

## 14.1 Model Comparison

Model A Logistic Regression performed better than Model A Random Forest in F1-score and recall.

Model B Random Forest achieved the highest baseline accuracy and F1-score, while Model B Logistic Regression achieved the highest ROC-AUC and PR-AUC.

## 14.2 Value of Laboratory Features

The inclusion of laboratory variables substantially improved Model B performance.

However, this improvement is influenced by the synthetic data-generation process, in which laboratory measurements were generated downstream of latent metabolic burden and target generation.

It must not be interpreted as a real-world performance improvement estimate.

## 14.3 Feature Contributions

BMI and age were the strongest Model A contributors.

HbA1c, OGTT, and fasting glucose dominated Model B.

These results reflect predictive relationships in the synthetic dataset, not causal evidence.

## 14.4 Threshold Optimization

Threshold optimization changed precision-recall trade-offs and improved F1-score for the evaluated models compared with their default operating points.

The selected thresholds are experiment-specific and have no clinical approval.

## 14.5 Subgroup Evaluation

Model A showed substantial variation across age groups, particularly low recall in the under-30 group.

Model B achieved stronger and more consistent synthetic subgroup results.

Neither result establishes fairness or generalization in real healthcare populations.

## 14.6 Probability Calibration

Sigmoid recalibration improved Brier scores and log loss for both logistic regression models.

This demonstrates the value of evaluating probability quality separately from classification performance.

# 15. Limitations

The project has important limitations.

1. All records and outcomes are artificially generated.
2. The dataset does not represent real patient records or a validated epidemiological population.
3. Target prevalence and regional distributions are synthetic design choices, not real-world estimates.
4. Laboratory measurements were generated downstream of latent metabolic burden and target generation, creating strong target associations.
5. Model B performance may therefore overstate what would be achievable in a real-world prediction setting.
6. Missingness was generated using independent configured probabilities and does not represent a validated clinical missingness mechanism.
7. The dataset has not been externally validated against real clinical records.
8. The subgroup analysis does not establish real-world fairness or demographic generalization.
9. No clinical decision thresholds have been established.
10. Calibration improvements on synthetic data do not demonstrate clinical probability reliability.
11. No prospective or temporal validation has been performed.
12. The results should not be used for medical diagnosis, treatment, screening decisions, or clinical decision-making.

# 16. Responsible Use

MedRisk v1.0 is an educational and experimental Data Science project.

It is intended to demonstrate:

- Synthetic healthcare data generation.
- Data quality validation.
- Exploratory data analysis.
- Machine learning model development.
- Evaluation and threshold optimization.
- Feature importance analysis.
- Subgroup performance analysis.
- Probability calibration.
- Reproducible experimental workflows.

It is not a medical device or clinically validated prediction system.

All generated records and predictions must be treated as synthetic experimental outputs.

# 17. Future Improvements

Potential future improvements include:

1. Evaluate the modeling workflow using appropriately governed, representative real-world datasets.
2. Introduce more realistic missingness mechanisms and test their effects on model performance.
3. Perform external validation using a separate data source.
4. Explore temporal validation and distribution-shift evaluation.
5. Add confidence intervals to performance and subgroup metrics.
6. Examine subgroup calibration and error distributions more thoroughly.
7. Evaluate probability calibration across different population segments.
8. Compare additional algorithms and regularization strategies.
9. Introduce cost-sensitive threshold selection using clearly defined application requirements.
10. Improve automated testing for modeling pipelines and leakage prevention.
11. Record exact package versions and experiment configurations.
12. Develop a reproducible experiment-tracking process.

# 18. Reproducibility and Project Artifacts

The project maintains its core data-generation, validation, modeling, and reporting artifacts.

## 18.1 Project Structure

```text
MedRisk/
|
|-- data/
|   |-- raw/
|       |-- medrisk_synthetic_diabetes.csv
|
|-- metadata/
|   |-- data_dictionary.csv
|   |-- generation_metadata.json
|
|-- reports/
|   |-- modeling/
|   |   |-- plots/
|   |   |   |-- calibration_curves.png
|   |   |   |-- recalibration_comparison.png
|   |   |
|   |   |-- A1_Logistic_threshold_validation.csv
|   |   |-- A2_RandomForest_threshold_validation.csv
|   |   |-- B1_Logistic_threshold_validation.csv
|   |   |-- B2_RandomForest_threshold_validation.csv
|   |   |-- Model_A_age_group_performance.csv
|   |   |-- Model_A_error_analysis.csv
|   |   |-- Model_A_permutation_importance.csv
|   |   |-- Model_A_permutation_importance.png
|   |   |-- Model_A_region_performance.csv
|   |   |-- Model_A_sex_performance.csv
|   |   |-- Model_B_age_group_performance.csv
|   |   |-- Model_B_error_analysis.csv
|   |   |-- Model_B_permutation_importance.csv
|   |   |-- Model_B_permutation_importance.png
|   |   |-- Model_B_region_performance.csv
|   |   |-- Model_B_sex_performance.csv
|   |   |-- baseline_model_comparison.csv
|   |   |-- calibration_curve_data.json
|   |   |-- calibration_metrics.csv
|   |   |-- recalibration_comparison.csv
|   |   |-- threshold_tuned_comparison.csv
|   |
|   |-- validation_report.json
|
|-- src/
|   |-- data_generation/
|   |   |-- generate_dataset.py
|   |
|   |-- eda/
|   |   |-- __init__.py
|   |   |-- 01_exploratory_data_analysis.py
|   |   |-- eda.py
|   |
|   |-- modeling/
|   |   |-- calibration_analysis.py
|   |   |-- feature_analysis.py
|   |   |-- feature_config.py
|   |   |-- probability_recalibration.py
|   |   |-- subgroup_analysis.py
|   |   |-- threshold_analysis.py
|   |   |-- train_baselines.py
|   |
|   |-- validation/
|       |-- validate_dataset.py
|
|-- tests/
|   |-- test_dataset.py
|
|-- .gitignore
|-- CITATION.cff
|-- LICENSE
|-- README.md
|-- MedRisk_Final_Technical_Report.md
|-- requirements.txt
|-- requirements-dev.txt
```

**Note:** Trained `.joblib` model files are generated locally and excluded from the public Git repository through `.gitignore`. They are not included in the published project tree.

## 18.2 Reproduction Commands

Run all commands from the project root directory.

### Install dependencies

```powershell
python -m pip install -r requirements-dev.txt
```

### Generate the synthetic dataset

```powershell
python src/data_generation/generate_dataset.py
```

### Validate the dataset

```powershell
python src/validation/validate_dataset.py
```

### Run automated tests

```powershell
python -m pytest -v
```

### Run exploratory data analysis

```powershell
python src/eda/01_exploratory_data_analysis.py
```

### Run baseline modeling

```powershell
python src/modeling/train_baselines.py
```

### Run threshold optimization

```powershell
python src/modeling/threshold_analysis.py
```

### Run feature importance and error analysis

```powershell
python src/modeling/feature_analysis.py
```

### Run subgroup analysis

```powershell
python src/modeling/subgroup_analysis.py
```

### Run calibration analysis

```powershell
python src/modeling/calibration_analysis.py
```

### Run probability recalibration

```powershell
python src/modeling/probability_recalibration.py
```

**Reproducibility note:** The dataset generator recreates the synthetic dataset using the documented generation configuration and seed. Run the modeling scripts in the documented sequence, beginning with baseline modeling. Model evaluation results must be interpreted in the context of the synthetic data-generation process.

## 18.3 Reproducibility Requirements

Reproducing the dataset requires the generator code, recorded seed, generation configuration, and a compatible software environment.

Reproducing the modeling experiments additionally requires the modeling scripts, feature definitions, split configurations, saved experiment settings, and compatible package versions.

The reported results correspond to the documented synthetic dataset and experimental configuration.

# 19. Final Conclusion

MedRisk v1.0 demonstrates an end-to-end synthetic healthcare machine learning workflow.

The project successfully generated a 20,000-record dataset, established automated validation, developed two feature configurations, trained four baseline models, optimized classification thresholds, evaluated feature importance and subgroup performance, and investigated probability recalibration.

The dataset passed all 24 programmed validation checks, and all 11 automated dataset tests passed.

The experiments showed that Model A and Model B behave differently depending on the information available to the models. They also demonstrated the importance of evaluating classification performance, threshold selection, subgroup results, and probability calibration as separate aspects of a machine learning system.

The most important limitation is the synthetic target-generation design. In particular, the strong relationship between laboratory measurements and the target makes Model B's high performance unsuitable as evidence of real-world clinical effectiveness.

MedRisk v1.0 should therefore be regarded as a reproducible educational and experimental project demonstrating practical Data Science and Machine Learning techniques, rather than a clinically validated diabetes prediction system.

**Final project status:** MedRisk v1.0 dataset generation, internal validation, automated tests, and documented modeling experiments completed.