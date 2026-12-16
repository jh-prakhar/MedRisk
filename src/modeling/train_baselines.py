
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from feature_config import (
    TARGET,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    LAB_FEATURES,
    MODEL_A_FEATURES,
    MODEL_B_FEATURES,
    FORBIDDEN_FEATURES,
)


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "medrisk_synthetic_diabetes.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "modeling"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# Preserve structural missingness for sex-specific variables.
for col in ["gestational_diabetes_history", "pcos_history"]:
    df[col] = df[col].map({
        0: "No",
        1: "Yes"
    }).fillna("Not applicable").astype(str)


# Model A: non-laboratory predictors
model_a_features = MODEL_A_FEATURES

# Model B: Model A + laboratory measurements
model_b_features = MODEL_B_FEATURES


# --------------------------------------------------
# 4. TRAIN / TEST SPLIT
# --------------------------------------------------

X = df[model_b_features]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True))


# --------------------------------------------------
# 5. PREPROCESSING PIPELINE
# --------------------------------------------------

def create_preprocessor(features):

    numeric_cols = [
        col for col in features
        if col in NUMERIC_FEATURES or col in LAB_FEATURES
    ]

    categorical_cols = [
        col for col in features
        if col in CATEGORICAL_FEATURES
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols)
    ])

    return preprocessor

# --------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------

experiments = {
    "A1_Logistic_Regression": {
        "features": model_a_features,
        "model": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    },

    "A2_Random_Forest": {
        "features": model_a_features,
        "model": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    },

    "B1_Logistic_Regression": {
        "features": model_b_features,
        "model": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    },

    "B2_Random_Forest": {
        "features": model_b_features,
        "model": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }
}


# --------------------------------------------------
# 7. TRAIN AND EVALUATE
# --------------------------------------------------

results = []

for experiment_name, config in experiments.items():

    print(f"\nTraining {experiment_name}...")

    features = config["features"]

    preprocessor = create_preprocessor(features)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", config["model"])
    ])

    pipeline.fit(
        X_train[features],
        y_train
    )

    predictions = pipeline.predict(X_test[features])
    probabilities = pipeline.predict_proba(X_test[features])[:, 1]

    metrics = {
        "experiment": experiment_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities)
    }

    results.append(metrics)

    print("\nEvaluation metrics:")
    for metric, value in metrics.items():
        if metric != "experiment":
            print(f"{metric}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save fitted pipeline
    model_path = MODEL_DIR / f"{experiment_name}.joblib"
    joblib.dump(pipeline, model_path)


# --------------------------------------------------
# 8. SAVE COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "baseline_model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nResults saved to:", REPORT_DIR)
print("Models saved to:", MODEL_DIR)
