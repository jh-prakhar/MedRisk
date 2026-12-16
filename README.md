# MedRisk v1.0
### Synthetic Clinical Dataset & Diabetes Risk Prediction

<p align="center">
  <strong>An end-to-end Data Science and Machine Learning project</strong><br>
  Synthetic data generation · Data validation · EDA · Classification · Calibration
</p>

---

## Project Overview

MedRisk is an end-to-end Data Science project focused on developing a synthetic healthcare dataset and evaluating machine learning approaches for diabetes risk prediction.

The project demonstrates a complete experimental workflow, from synthetic data generation and automated quality checks to model development, threshold optimization, feature importance, subgroup evaluation, and probability calibration.

**Important:** MedRisk uses entirely synthetic data. It is an educational and experimental project, not a clinically validated diagnostic or screening system.

## Project Highlights

| Component | Details |
|---|---|
| Dataset | MedRisk Synthetic Diabetes Risk Dataset |
| Version | 1.0.0 |
| Records | 20,000 |
| Features and fields | 30 columns |
| Target | `diabetes_status` |
| Positive class prevalence | 20.28% |
| Machine learning task | Binary classification |
| Models | Logistic Regression, Random Forest |
| Validation checks | 24/24 passed |
| Automated tests | 11/11 passed |
| Random seed | 42 |

## Machine Learning Workflow

The project follows a structured machine learning pipeline:

```mermaid
flowchart TD
    A["Synthetic Data Generation"] --> B["Raw Dataset"]
    B --> C["Data Quality Validation"]
    C --> D["Exploratory Data Analysis"]
    D --> E["Feature Configuration"]
    E --> F["Train/Test Split"]
    F --> G["Baseline Model Training"]
    G --> H["Threshold Optimization"]
    H --> I["Model Evaluation"]
    I --> J["Feature Importance"]
    I --> K["Subgroup Analysis"]
    I --> L["Probability Calibration"]
    J --> M["Technical Report"]
    K --> M
    L --> M
```

## Dataset

The dataset contains 20,000 synthetic records and 30 columns.

It includes the following categories:

| Category | Example variables |
|---|---|
| Demographics | Age, sex, region |
| Anthropometric | BMI, waist circumference |
| Lifestyle | Physical activity, diet quality, sleep |
| Medical history | Family history, hypertension history |
| Laboratory | HbA1c, fasting glucose, OGTT, lipid measurements |
| Target | `diabetes_status` |

### Target Distribution

The target variable is `diabetes_status`:

- `0` — Synthetic negative class
- `1` — Synthetic positive class

| Class | Percentage |
|---|---:|
| Negative | 79.72% |
| Positive | 20.28% |

The positive class prevalence is a synthetic design choice, not an estimate of real-world diabetes prevalence.

## Feature Configurations

Two feature configurations were developed to investigate the effect of laboratory information.

**Model A — Non-Laboratory Features**

Uses demographic, lifestyle, anthropometric, and medical-history information.

**Model B — Laboratory-Enhanced Features**

Uses Model A features together with laboratory measurements.

The following columns are excluded from model inputs:

- `patient_id`
- `metabolic_risk_score`
- `diabetes_status`

The synthetic metabolic risk score is excluded because it is derived from latent risk and could introduce target leakage.

## Model Performance

Four baseline classifiers were evaluated using a stratified 80/20 train-test split.

| Model | Algorithm | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| A1 | Logistic Regression | 0.7085 | 0.3822 | 0.7102 | 0.4970 | 0.7848 | 0.5133 |
| A2 | Random Forest | 0.8140 | 0.5727 | 0.3255 | 0.4151 | 0.7694 | 0.4864 |
| B1 | Logistic Regression | 0.9135 | 0.7309 | 0.9075 | 0.8097 | 0.9739 | 0.9238 |
| B2 | Random Forest | 0.9348 | 0.8429 | 0.8335 | 0.8382 | 0.9701 | 0.9091 |

### Threshold Optimization

Classification thresholds were optimized using validation data to maximize F1-score.

| Model | Selected threshold | Test F1-score |
|---|---:|---:|
| A1 Logistic Regression | 0.56 | 0.5035 |
| A2 Random Forest | 0.26 | 0.4818 |
| B1 Logistic Regression | 0.74 | 0.8416 |
| B2 Random Forest | 0.46 | 0.8404 |

Threshold selection changes the precision-recall trade-off. It does not change the underlying ROC-AUC or PR-AUC ranking metrics.

These thresholds are experimental, not clinically approved.

## Feature Importance

Permutation importance was used to investigate the contribution of individual features.

**Model A — Top contributors**

| Feature | Mean importance |
|---|---:|
| BMI | 0.1390 |
| Age | 0.1002 |
| Family history | 0.0346 |
| Physical activity | 0.0209 |
| Waist circumference | 0.0132 |

**Model B — Top contributors**

| Feature | Mean importance |
|---|---:|
| HbA1c | 0.2686 |
| OGTT | 0.1599 |
| Fasting glucose | 0.1477 |
| BMI | 0.0147 |
| Age | 0.0047 |

Importance values represent predictive contribution within this experiment, not causal relationships.

## Probability Calibration

Sigmoid probability recalibration was performed for both Logistic Regression models using five-fold cross-validation on training data.

| Model | Original Brier | Calibrated Brier | Original Log Loss | Calibrated Log Loss |
|---|---:|---:|---:|---:|
| A1 Logistic | 0.1887 | 0.1302 | 0.5564 | 0.4131 |
| B1 Logistic | 0.0630 | 0.0468 | 0.2121 | 0.1586 |

Both models showed improved Brier scores and log loss on the held-out synthetic test set.

These results do not establish reliable clinical probabilities.

## Subgroup Analysis

Model performance was also examined across:

- Sex
- Age groups
- Geographic regions

The analysis explored differences in precision, recall, F1-score, accuracy, and predicted positive rates.

Model A showed particularly low recall in the under-30 age group. Model B showed more consistent synthetic subgroup results.

These findings are descriptive only. They do not establish real-world fairness or demographic generalization.

## Data Validation

The dataset was evaluated using a dedicated validation script.

**Validation result: 24/24 checks passed.**

Validation included:

- Dataset dimensions and schema.
- Unique patient identifiers.
- Duplicate records.
- Binary target validity.
- Target prevalence.
- Numerical ranges.
- Categorical values.
- Structural missingness.
- Missingness bounds.
- Selected feature relationships.

### Automated Testing

The test suite uses pytest.

```text
11 passed in 2.15s
```

The tests cover dataset dimensions, duplicates, prevalence, structural missingness, numerical ranges, categorical values, binary columns, feature definitions, missingness, and reproducibility.

These tests validate dataset generation and construction rules, not clinical validity or model generalization.

## Project Structure

```text
diabetes/
│
├── data/
│   └── raw/
│       └── medrisk_synthetic_diabetes.csv
│
├── metadata/
│   ├── data_dictionary.csv
│   └── generation_metadata.json
│
├── models/
│   ├── A1_Logistic_Regression_sigmoid_calibrated.joblib
│   ├── A1_Logistic_threshold_tuned.joblib
│   ├── A2_Random_Forest.joblib
│   ├── B1_Logistic_Regression_sigmoid_calibrated.joblib
│   ├── B1_Logistic_threshold_tuned.joblib
│   └── B2_Random_Forest.joblib
│
├── reports/
│   ├── modeling/
│   │   ├── plots/
│   │   ├── baseline_model_comparison.csv
│   │   ├── calibration_metrics.csv
│   │   ├── calibration_curve_data.json
│   │   ├── subgroup analysis outputs
│   │   ├── threshold validation outputs
│   │   └── feature importance outputs
│   │
│   └── validation_report.json
│
├── src/
│   ├── data_generation/
│   │   └── generate_dataset.py
│   │
│   ├── eda/
│   │
│   ├── modeling/
│   │   ├── feature_config.py
│   │   ├── train_baselines.py
│   │   ├── threshold_analysis.py
│   │   ├── feature_analysis.py
│   │   ├── subgroup_analysis.py
│   │   ├── calibration_analysis.py
│   │   └── probability_recalibration.py
│   │
│   └── validation/
│       └── validate_dataset.py
│
├── tests/
│   └── test_dataset.py
│
├── CITATION.cff
├── LICENSE
├── README.md
├── requirements.txt
├── requirements-dev.txt
└── MedRisk_Final_Technical_Report.md
```

## Installation

Clone the repository:

```powershell
git clone <repository-url>
cd diabetes
```

Install dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

### Requirements

Main dependencies:

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Pytest

## Reproducing the Project

Run the following commands from the project root.

### 1. Generate the dataset

```powershell
python src/data_generation/generate_dataset.py
```

### 2. Validate the dataset

```powershell
python src/validation/validate_dataset.py
```

### 3. Run automated tests

```powershell
python -m pytest -v
```

### 4. Train baseline models

```powershell
python src/modeling/train_baselines.py
```

### 5. Perform threshold optimization

```powershell
python src/modeling/threshold_analysis.py
```

### 6. Perform feature importance analysis

```powershell
python src/modeling/feature_analysis.py
```

### 7. Perform subgroup analysis

```powershell
python src/modeling/subgroup_analysis.py
```

### 8. Perform calibration analysis

```powershell
python src/modeling/calibration_analysis.py
```

### 9. Perform probability recalibration

```powershell
python src/modeling/probability_recalibration.py
```

The modeling scripts generate model artifacts and experiment outputs under `models/` and `reports/modeling/`.

## Reproducibility

The dataset generator uses a fixed random seed of 42.

Generation configuration is recorded in:

```text
metadata/generation_metadata.json
```

The data dictionary is available at:

```text
metadata/data_dictionary.csv
```

Validation results are stored at:

```text
reports/validation_report.json
```

For reproducible modeling experiments, use the documented feature configuration, split settings, scripts, and compatible package versions.

## Limitations and Responsible Use

This project has several important limitations:

1. All records and outcomes are artificially generated.
2. The dataset is not a representative sample of real patients.
3. Target prevalence and regional distributions are synthetic design choices.
4. Laboratory measurements were generated downstream of latent metabolic burden and target generation.
5. Model B's high performance is influenced by this synthetic relationship and must not be interpreted as real-world clinical performance.
6. Missingness was generated using independent configured probabilities rather than a validated clinical missingness mechanism.
7. No external validation using real clinical records has been performed.
8. Subgroup results do not establish real-world fairness.
9. No clinically approved decision thresholds exist.

**This dataset and its models must not be used for diagnosis, treatment, medical screening, or clinical decision-making.**

## Future Work

Potential improvements include:

- External validation using appropriately governed real-world datasets.
- More realistic missingness mechanisms.
- Temporal validation and distribution-shift analysis.
- Confidence intervals for model and subgroup metrics.
- More extensive subgroup calibration evaluation.
- Cost-sensitive threshold selection.
- Improved automated tests for modeling pipelines.
- Experiment tracking and environment versioning.

## Documentation

For detailed methodology, experiment results, validation details, and limitations, see:

`MedRisk_Final_Technical_Report.md`

## License

See the repository's `LICENSE` file for licensing terms.

## Disclaimer

MedRisk v1.0 is an educational and experimental synthetic Data Science project.

It is not a medical device, diagnostic tool, or clinically validated diabetes risk prediction system.

All data and predictions are synthetic and must not be used for real medical decisions.