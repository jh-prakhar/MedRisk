
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import brier_score_loss, log_loss
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from feature_config import TARGET

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "medrisk_synthetic_diabetes.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "modeling"
PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
MODEL_FILES = {
"A1_Logistic_Regression": MODEL_DIR / "A1_Logistic_threshold_tuned.joblib",
"B1_Logistic_Regression": MODEL_DIR / "B1_Logistic_threshold_tuned.joblib",
}


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["patient_id","metabolic_risk_score"])
y = df[TARGET]

# Convert sex-specific fields to categorical values
for col in [
    "gestational_diabetes_history",
    "pcos_history"
]:
    X[col] = (
        X[col]
        .map({0: "No", 1: "Yes"})
        .fillna("Not applicable")
        .astype(str)
    )

# Same stratified split used in earlier experiments
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


# --------------------------------------------------
# 3. Evaluate calibration
# --------------------------------------------------

results = []
calibration_data = {}

for model_name, model_path in MODEL_FILES.items():

    print(f"\nEvaluating {model_name}...")

    model = joblib.load(model_path)

    # Probability of positive class
    probabilities = model.predict_proba(X_test)[:, 1]

    # Probability evaluation metrics
    brier = brier_score_loss(y_test, probabilities)

    logloss = log_loss(
        y_test,
        probabilities,
        labels=[0, 1]
    )

    results.append({
        "model": model_name,
        "brier_score": brier,
        "log_loss": logloss
    })

    # Calculate calibration curve
    observed_rate, predicted_mean = calibration_curve(
        y_test,
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    calibration_data[model_name] = {
        "observed_rate": observed_rate.tolist(),
        "predicted_mean": predicted_mean.tolist()
    }

    print(f"Brier Score: {brier:.4f}")
    print(f"Log Loss: {logloss:.4f}")


# --------------------------------------------------
# 4. Save metrics
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "calibration_metrics.csv",
    index=False
)

with open(
    REPORT_DIR / "calibration_curve_data.json",
    "w"
) as file:
    json.dump(calibration_data, file, indent=4)


# --------------------------------------------------
# 5. Plot calibration curves
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

for model_name, values in calibration_data.items():

    plt.plot(
        values["predicted_mean"],
        values["observed_rate"],
        marker="o",
        label=model_name
    )

plt.xlabel("Mean predicted probability")
plt.ylabel("Observed positive rate")
plt.title("Calibration Curves - MedRisk")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig(
    PLOT_DIR / "calibration_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nCalibration analysis completed.")
print(results_df)
