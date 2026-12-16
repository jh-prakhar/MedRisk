
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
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
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "medrisk_synthetic_diabetes.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/modeling"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

for col in ["gestational_diabetes_history", "pcos_history"]:
    df[col] = df[col].map({0: "No", 1: "Yes"})
    df[col] = df[col].fillna("Not applicable").astype(str)

model_a_features = MODEL_A_FEATURES
model_b_features = MODEL_B_FEATURES

X = df[model_b_features]
y = df[TARGET]

# Recreate original 80:20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Reserve part of training data for threshold selection
X_subtrain, X_valid, y_subtrain, y_valid = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    stratify=y_train,
    random_state=21
)


def create_pipeline(features, model):

    numeric_cols = [
        col for col in features
        if col in NUMERIC_FEATURES or col in LAB_FEATURES
    ]

    categorical_cols = [
        col for col in features
        if col in CATEGORICAL_FEATURES
    ]

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols),

        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])


experiments = {
    "A1_Logistic": (
        model_a_features,
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "A2_RandomForest": (
        model_a_features,
        RandomForestClassifier(
            n_estimators=300,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    ),

    "B1_Logistic": (
        model_b_features,
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    ),

    "B2_RandomForest": (
        model_b_features,
        RandomForestClassifier(
            n_estimators=300,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )
    )
}


results = []

for name, (features, model) in experiments.items():

    print(f"\nProcessing {name}")

    # Phase 1: select threshold on validation data
    validation_pipeline = create_pipeline(
        features, clone(model))

    validation_pipeline.fit(
        X_subtrain[features], y_subtrain
    )

    valid_probabilities = validation_pipeline.predict_proba(
        X_valid[features]
    )[:, 1]

    thresholds = np.arange(0.10, 0.91, 0.02)

    threshold_scores = []

    for threshold in thresholds:
        valid_predictions = (
            valid_probabilities >= threshold
        ).astype(int)

        threshold_scores.append({
            "threshold": threshold,
            "f1": f1_score(
                y_valid,
                valid_predictions,
                zero_division=0
            ),
            "precision": precision_score(
                y_valid,
                valid_predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_valid,
                valid_predictions,
                zero_division=0
            )
        })

    threshold_df = pd.DataFrame(threshold_scores)

    if threshold_df.empty:
        raise ValueError("No threshold results available.")
    best_row = threshold_df.sort_values(by=["f1", "threshold"],
                                        ascending=[False, True],
                                        kind="stable").iloc[0]
    selected_threshold = float(best_row["threshold"])

    print("Selected threshold:", selected_threshold)
    print("Validation F1:", round(best_row["f1"], 4))

    # Phase 2: retrain using full original training data
    final_pipeline = create_pipeline(
        features, clone(model))

    final_pipeline.fit(
        X_train[features], y_train
    )

    test_probabilities = final_pipeline.predict_proba(
        X_test[features]
    )[:, 1]

    test_predictions = (
        test_probabilities >= selected_threshold
    ).astype(int)

    cm = confusion_matrix(y_test, test_predictions)

    metrics = {
        "experiment": name,
        "selected_threshold": selected_threshold,
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(
            y_test, test_predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, test_predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, test_predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, test_probabilities),
        "pr_auc": average_precision_score(
            y_test, test_probabilities
        ),
        "true_negative": int(cm[0, 0]),
        "false_positive": int(cm[0, 1]),
        "false_negative": int(cm[1, 0]),
        "true_positive": int(cm[1, 1])
    }

    results.append(metrics)

    joblib.dump(
        final_pipeline,
        MODEL_DIR / f"{name}_threshold_tuned.joblib"
    )

    threshold_df.to_csv(
        REPORT_DIR / f"{name}_threshold_validation.csv",
        index=False
    )

    print("Test metrics:", metrics)


results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "threshold_tuned_comparison.csv",
    index=False
)

print("\nFINAL THRESHOLD COMPARISON")
print(results_df.to_string(index=False))
