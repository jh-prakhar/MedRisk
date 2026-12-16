
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from feature_config import (
    TARGET,
    MODEL_A_FEATURES,
    MODEL_B_FEATURES,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" /"medrisk_synthetic_diabetes.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports/modeling"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["patient_id","metabolic_risk_score"])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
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

models = {
    "Model_A": {
        "file": "A1_Logistic_threshold_tuned.joblib",
        "features": MODEL_A_FEATURES,
        "threshold": 0.56
    },
    "Model_B": {
        "file": "B1_Logistic_threshold_tuned.joblib",
        "features": MODEL_B_FEATURES,
        "threshold": 0.74
    }
}

for model_name, config in models.items():

    print(f"\n========== {model_name} ==========")

    model = joblib.load(MODEL_DIR / config["file"])

    probabilities = model.predict_proba(
        X_test[config["features"]]
    )[:, 1]

    predictions = (
        probabilities >= config["threshold"]
    ).astype(int)

    results = X_test.copy()
    results["actual"] = y_test.values
    results["predicted"] = predictions

    results["error_type"] = np.select(
        [
            (results["actual"] == 0) & (results["predicted"] == 1),
            (results["actual"] == 1) & (results["predicted"] == 0)
        ],
        ["False Positive", "False Negative"],
        default="Correct"
    )

    # Age groups
    results["age_group"] = pd.cut(
        results["age"],
        bins=[0, 30, 40, 50, 60, 120],
        labels=["Under 30", "30-39", "40-49", "50-59", "60+"],
        right=False
    )

    for group_col in ["sex", "region", "age_group"]:

        subgroup_results = []

        for group, subset in results.groupby(
            group_col, observed=True, dropna=False
        ):

            if len(subset) < 20:
                continue

            subgroup_results.append({
                "group": str(group),
                "sample_size": len(subset),
                "actual_positive_rate": subset["actual"].mean(),
                "predicted_positive_rate": subset["predicted"].mean(),
                "accuracy": accuracy_score(
                    subset["actual"], subset["predicted"]
                ),
                "precision": precision_score(
                    subset["actual"], subset["predicted"],
                    zero_division=0
                ),
                "recall": recall_score(
                    subset["actual"], subset["predicted"],
                    zero_division=0
                ),
                "f1": f1_score(
                    subset["actual"], subset["predicted"],
                    zero_division=0
                ),
                "false_positive_count": (
                    subset["error_type"] == "False Positive"
                ).sum(),
                "false_negative_count": (
                    subset["error_type"] == "False Negative"
                ).sum()
            })

        subgroup_df = pd.DataFrame(subgroup_results)

        print(f"\nPerformance by {group_col}:")
        print(subgroup_df.to_string(index=False))

        subgroup_df.to_csv(
            REPORT_DIR /
            f"{model_name}_{group_col}_performance.csv",
            index=False
        )

print("\nSubgroup analysis completed.")
