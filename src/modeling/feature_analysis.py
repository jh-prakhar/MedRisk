
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from feature_config import (
    TARGET,
    MODEL_A_FEATURES,
    MODEL_B_FEATURES,
)


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/modeling"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "raw" / "medrisk_synthetic_diabetes.csv")

# Recreate the original test split
from sklearn.model_selection import train_test_split

X = df.drop(columns=[
    TARGET,
    "patient_id",
    "metabolic_risk_score"
])

y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

for col in ["gestational_diabetes_history", "pcos_history"]:
    X_train[col] = (
        X_train[col].map({0: "No", 1: "Yes"})
        .fillna("Not applicable").astype(str)
    )
    X_test[col] = (
        X_test[col].map({0: "No", 1: "Yes"})
        .fillna("Not applicable").astype(str)
    )

model_a_features = MODEL_A_FEATURES
model_b_features = MODEL_B_FEATURES


# Define model-specific features
model_a_features = [
    "age", "bmi", "waist_circumference",
    "systolic_bp", "diastolic_bp",
    "sedentary_hours", "sugary_drinks_weekly",
    "sleep_hours", "family_history",
    "hypertension_history", "cardiovascular_history",
    "sex", "region", "physical_activity",
    "diet_quality", "smoking_status",
    "alcohol_frequency",
    "gestational_diabetes_history", "pcos_history"
]

lab_features = [
    "hba1c", "fasting_glucose", "ogtt_2hr",
    "total_cholesterol", "hdl", "ldl",
    "triglycerides", "creatinine"
]

model_b_features = model_a_features + lab_features

models = {
    "Model_A": (
        MODEL_DIR / "A1_Logistic_threshold_tuned.joblib",
        MODEL_A_FEATURES
    ),
    "Model_B": (
        MODEL_DIR / "B1_Logistic_threshold_tuned.joblib",
        MODEL_B_FEATURES
    )
}

for name, (model_path, features) in models.items():

    print(f"\nAnalysing {name}")

    pipeline = joblib.load(model_path)

    # Permutation importance measures change in model score
    # when one input feature is shuffled.
    importance = permutation_importance(
        pipeline,
        X_test[features],
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "feature": features,
        "importance_mean": importance.importances_mean, # type: ignore
        "importance_std": importance.importances_std # type: ignore
    }).sort_values("importance_mean", ascending=False)

    importance_df.to_csv(
        REPORT_DIR / f"{name}_permutation_importance.csv",
        index=False
    )

    print("\nTop 15 features:")
    print(importance_df.head(15).to_string(index=False))

    # Plot top 15
    plot_df = importance_df.head(15).sort_values(
        "importance_mean"
    )

    plt.figure(figsize=(10, 7))
    plt.barh(
        plot_df["feature"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"]
    )
    plt.title(f"{name}: Permutation Importance")
    plt.xlabel("Decrease in average precision after shuffling")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / f"{name}_permutation_importance.png",
        dpi=150
    )
    plt.close()

    # Error analysis at the validation-selected threshold
    threshold = {
        "Model_A": 0.56,
        "Model_B": 0.74
    }[name]

    probabilities = pipeline.predict_proba(
        X_test[features]
    )[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    errors = X_test[features].copy()
    errors["actual"] = y_test.values
    errors["predicted"] = predictions
    errors["predicted_probability"] = probabilities

    errors["error_type"] = np.select(
        [
            (errors["actual"] == 0) & (errors["predicted"] == 1),
            (errors["actual"] == 1) & (errors["predicted"] == 0)
        ],
        ["False Positive", "False Negative"],
        default="Correct"
    )

    errors.to_csv(
        REPORT_DIR / f"{name}_error_analysis.csv",
        index=False
    )

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

print("\nFeature analysis completed.")
