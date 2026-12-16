
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split
from feature_config import TARGET

# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "raw" / "medrisk_synthetic_diabetes.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "modeling"
PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Use the exact filenames that worked in your previous
# calibration_analysis.py script.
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

# Handle structurally missing sex-specific features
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


# Reproduce the original train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)


# --------------------------------------------------
# 3. Recalibration
# --------------------------------------------------

results = []
calibration_data = {}

for model_name, model_path in MODEL_FILES.items():

    print(f"\nProcessing {model_name}...")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    # Load original fitted pipeline
    original_model = joblib.load(model_path)

    # Original probabilities
    original_probabilities = (
        original_model.predict_proba(X_test)[:, 1]
    )

    original_brier = brier_score_loss(
        y_test,
        original_probabilities
    )

    original_logloss = log_loss(
        y_test,
        original_probabilities,
        labels=[0, 1]
    )

    # Sigmoid calibration using training data only.
    # Internal CV prevents the calibrator from learning
    # from predictions made on the same training rows.
    calibrated_model = CalibratedClassifierCV(
        estimator=original_model,
        method="sigmoid",
        cv=5
    )

    calibrated_model.fit(X_train, y_train)

    # Evaluate calibrated probabilities on untouched test data
    calibrated_probabilities = (
        calibrated_model.predict_proba(X_test)[:, 1]
    )

    calibrated_brier = brier_score_loss(
        y_test,
        calibrated_probabilities
    )

    calibrated_logloss = log_loss(
        y_test,
        calibrated_probabilities,
        labels=[0, 1]
    )

    # Save calibrated model
    calibrated_path = (
        MODEL_DIR / f"{model_name}_sigmoid_calibrated.joblib"
    )

    joblib.dump(calibrated_model, calibrated_path)

    # Save comparison metrics
    results.append({
        "model": model_name,
        "original_brier": original_brier,
        "calibrated_brier": calibrated_brier,
        "original_log_loss": original_logloss,
        "calibrated_log_loss": calibrated_logloss
    })

    # Calibration curves
    original_observed, original_predicted = calibration_curve(
        y_test,
        original_probabilities,
        n_bins=10,
        strategy="quantile"
    )

    calibrated_observed, calibrated_predicted = calibration_curve(
        y_test,
        calibrated_probabilities,
        n_bins=10,
        strategy="quantile"
    )

    calibration_data[model_name] = {
        "original": {
            "predicted": original_predicted.tolist(),
            "observed": original_observed.tolist()
        },
        "calibrated": {
            "predicted": calibrated_predicted.tolist(),
            "observed": calibrated_observed.tolist()
        }
    }

    print(f"Original Brier: {original_brier:.4f}")
    print(f"Calibrated Brier: {calibrated_brier:.4f}")
    print(f"Original Log Loss: {original_logloss:.4f}")
    print(f"Calibrated Log Loss: {calibrated_logloss:.4f}")


# --------------------------------------------------
# 4. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "recalibration_comparison.csv",
    index=False
)

print("\nRecalibration comparison:")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 5. Plot before-and-after calibration
# --------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, (model_name, values) in zip(
    axes,
    calibration_data.items()
):

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    ax.plot(
        values["original"]["predicted"],
        values["original"]["observed"],
        marker="o",
        label="Original"
    )

    ax.plot(
        values["calibrated"]["predicted"],
        values["calibrated"]["observed"],
        marker="o",
        label="Sigmoid calibrated"
    )

    ax.set_title(model_name)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive rate")
    ax.legend()
    ax.grid(alpha=0.3)

plt.suptitle("Before vs After Probability Calibration")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "recalibration_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nProbability recalibration completed.")
