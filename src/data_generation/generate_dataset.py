"""
MedRisk v1.0 — Synthetic diabetes-risk research dataset generator.

IMPORTANT:
- All records are synthetic and do not represent real people.
- The target is generated from an explicit, illustrative latent-risk mechanism.
- This is not a clinically validated disease model or diagnostic instrument.
- Clinical measurements are generated downstream of latent metabolic burden
  and the synthetic outcome; they are not used to generate the target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

SEED = 42
N_DEFAULT = 20_000

REGIONS = [
    "South_Asia", "East_Asia", "Southeast_Asia", "Europe",
    "Sub_Saharan_Africa", "Middle_East_North_Africa",
    "North_America", "Latin_America_Caribbean", "Oceania"
]
REGION_PROBS = np.array([0.18, 0.12, 0.10, 0.15, 0.12, 0.10, 0.10, 0.08, 0.05])

FEATURE_COLUMNS = [
    "age", "sex", "region", "family_history", "bmi",
    "waist_circumference", "systolic_bp", "diastolic_bp",
    "physical_activity", "sedentary_hours", "diet_quality",
    "sugary_drinks_weekly", "smoking_status", "alcohol_frequency",
    "sleep_hours", "gestational_diabetes_history", "pcos_history",
    "hypertension_history", "cardiovascular_history",
]
LAB_COLUMNS = [
    "hba1c", "fasting_glucose", "ogtt_2hr", "total_cholesterol",
    "hdl", "ldl", "triglycerides", "creatinine"
]
MODEL_A_FEATURES = FEATURE_COLUMNS.copy()
MODEL_B_FEATURES = FEATURE_COLUMNS + LAB_COLUMNS

def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))

def calibrate_intercept(linear_predictor: np.ndarray, target_prevalence: float) -> float:
    """Find intercept so mean predicted probability matches design prevalence."""
    lo, hi = -15.0, 15.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if sigmoid(linear_predictor + mid).mean() < target_prevalence:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def generate_dataset(n: int = N_DEFAULT, seed: int = SEED,
                     target_prevalence: float = 0.20) -> Tuple[pd.DataFrame, Dict]:
    if n < 100:
        raise ValueError("n must be at least 100.")
    if not 0.05 <= target_prevalence <= 0.50:
        raise ValueError("target_prevalence must be between 0.05 and 0.50.")

    rng = np.random.default_rng(seed)

    # 1. Demographics: heterogeneous synthetic international adult population.
    age = np.clip(np.rint(rng.beta(2.2, 2.5, n) * 62 + 18), 18, 80).astype(int)
    sex = rng.choice(["Female", "Male"], size=n, p=[0.51, 0.49])
    region = rng.choice(REGIONS, size=n, p=REGION_PROBS)

    # Regional effects are illustrative distribution shifts, not population estimates.
    region_bmi_shift = {
        "South_Asia": 0.2, "East_Asia": -0.4, "Southeast_Asia": -0.1,
        "Europe": 0.3, "Sub_Saharan_Africa": -0.2,
        "Middle_East_North_Africa": 0.6, "North_America": 0.8,
        "Latin_America_Caribbean": 0.4, "Oceania": 0.5
    }
    r_bmi = np.array([region_bmi_shift[x] for x in region])

    # 2. Lifestyle and inherited factors.
    family_history = rng.binomial(1, sigmoid(-1.15 + 0.012 * (age - 40)), n)
    activity_latent = rng.normal(0, 1, n) - 0.012 * (age - 40)
    physical_activity = np.where(activity_latent > 0.55, "High",
                          np.where(activity_latent < -0.55, "Low", "Moderate"))
    sedentary_hours = np.clip(
        rng.normal(7.1, 1.7, n) - 0.55 * (physical_activity == "High")
        + 0.45 * (physical_activity == "Low"), 1.0, 14.0
    )
    diet_latent = rng.normal(0, 1, n) + 0.25 * (region == "North_America")
    diet_quality = np.where(diet_latent > 0.55, "Good",
                     np.where(diet_latent < -0.55, "Poor", "Average"))
    sugary_drinks_weekly = np.clip(
        np.rint(rng.gamma(2.0, 1.7, n) + 1.2 * (diet_quality == "Poor")), 0, 25
    ).astype(int)
    smoking_status = rng.choice(["Never", "Former", "Current"], n, p=[0.66, 0.20, 0.14])
    alcohol_frequency = rng.choice(["Never", "Occasional", "Frequent"], n, p=[0.34, 0.51, 0.15])
    sleep_hours = np.clip(rng.normal(7.1, 1.0, n) - 0.25 * (sedentary_hours > 10), 3.5, 10.5)

    # 3. Anthropometrics with correlated BMI and waist circumference.
    bmi = np.clip(
        rng.normal(25.4, 4.8, n) + r_bmi
        + 0.035 * (age - 40)
        + 0.85 * (physical_activity == "Low")
        - 0.45 * (physical_activity == "High")
        + 0.65 * (diet_quality == "Poor"),
        16.0, 48.0
    )
    sex_waist = np.where(sex == "Male", 5.0, 0.0)
    waist_circumference = np.clip(
        49.0 + 2.05 * bmi + sex_waist + rng.normal(0, 6.0, n), 55, 145
    )

    # 4. Relevant medical history.
    gestational = np.full(n, np.nan)
    female_mask = sex == "Female"
    gestational[female_mask] = rng.binomial(
        1, sigmoid(-3.0 + 0.035 * (age[female_mask] - 30)
                   + 0.035 * (bmi[female_mask] - 25))
    )
    pcos = np.full(n, np.nan)
    pcos[female_mask] = rng.binomial(
        1, sigmoid(-2.2 + 0.035 * (bmi[female_mask] - 25))
    )
    hypertension_history = rng.binomial(
        1, sigmoid(-3.1 + 0.045 * (age - 40) + 0.075 * (bmi - 25))
    )
    cardiovascular_history = rng.binomial(
        1, sigmoid(-4.1 + 0.055 * (age - 45) + 0.55 * hypertension_history)
    )

    # 5. Latent metabolic-risk mechanism. Laboratory values are NOT inputs here.
    age_z = (age - 45) / 15
    bmi_z = (bmi - 25) / 5
    waist_z = (waist_circumference - 90) / 15
    sedentary_z = (sedentary_hours - 7) / 2
    sleep_z = (7 - sleep_hours) / 1.5
    low_activity = (physical_activity == "Low").astype(float)
    poor_diet = (diet_quality == "Poor").astype(float)
    former_or_current_smoking = np.isin(smoking_status, ["Former", "Current"]).astype(float)
    frequent_alcohol = (alcohol_frequency == "Frequent").astype(float)
    gestational_num = np.nan_to_num(gestational, nan=0.0)
    pcos_num = np.nan_to_num(pcos, nan=0.0)

    linear_predictor = (
        0.62 * age_z
        + 0.78 * bmi_z
        + 0.25 * waist_z
        + 0.78 * family_history
        + 0.38 * low_activity
        + 0.17 * sedentary_z
        + 0.22 * poor_diet
        + 0.08 * (sugary_drinks_weekly / 5)
        + 0.20 * sleep_z
        + 0.34 * gestational_num
        + 0.18 * pcos_num
        + 0.24 * hypertension_history
        + 0.17 * cardiovascular_history
        + 0.08 * former_or_current_smoking
        + 0.04 * frequent_alcohol
        + rng.normal(0, 0.48, n)  # unobserved synthetic heterogeneity
    )
    intercept = calibrate_intercept(linear_predictor, target_prevalence)
    probability = sigmoid(linear_predictor + intercept)
    diabetes_status = rng.binomial(1, probability, n)

    # Continuous latent burden used to create associated clinical measurements.
    # It is a simulation construct, not an observed clinical variable.
    metabolic_risk_score = (
        50 + 12 * (linear_predictor + intercept)
        + 7 * diabetes_status + rng.normal(0, 7, n)
    )
    metabolic_z = (metabolic_risk_score - 50) / 15

    # 6. Clinical measurements generated after outcome; noisy, correlated,
    # and not used to define the outcome.
    hba1c = np.clip(
        5.25 + 0.34 * metabolic_z + 0.63 * diabetes_status + rng.normal(0, 0.38, n),
        4.0, 13.5
    )
    fasting_glucose = np.clip(
        91 + 9.0 * metabolic_z + 20.0 * diabetes_status + rng.normal(0, 13, n),
        55, 300
    )
    ogtt_2hr = np.clip(
        112 + 12.0 * metabolic_z + 31.0 * diabetes_status
        + 0.55 * (fasting_glucose - 90) + rng.normal(0, 22, n),
        65, 400
    )
    systolic_bp = np.clip(
        np.rint(112 + 0.38 * (age - 40) + 0.75 * (bmi - 25)
                + 5 * hypertension_history + rng.normal(0, 12, n)), 85, 210
    ).astype(int)
    diastolic_bp = np.clip(
        np.rint(72 + 0.16 * (age - 40) + 0.45 * (bmi - 25)
                + 3 * hypertension_history + rng.normal(0, 8, n)), 45, 125
    ).astype(int)
    total_cholesterol = np.clip(
        184 + 0.42 * (age - 40) + 0.65 * (bmi - 25)
        + 5 * metabolic_z + rng.normal(0, 27, n), 90, 360
    )
    hdl = np.clip(
        55 - 0.65 * (bmi - 25) - 2.8 * metabolic_z
        + np.where(sex == "Female", 5, 0) + rng.normal(0, 10, n), 15, 110
    )
    triglycerides = np.clip(
        112 + 17 * metabolic_z + 2.0 * (bmi - 25)
        + rng.normal(0, 38, n), 35, 600
    )
    ldl = np.clip(
        total_cholesterol - hdl - triglycerides / 5 + rng.normal(0, 8, n),
        25, 280
    )
    creatinine = np.clip(
        np.where(sex == "Male", 0.96, 0.78)
        + 0.0018 * (age - 40) + rng.normal(0, 0.19, n), 0.25, 4.0
    )

    # 7. Controlled missingness. NA for not-applicable history is structural,
    # while other missing values simulate incomplete records.
    frame = pd.DataFrame({
        "patient_id": [f"MR{seed:03d}{i:06d}" for i in range(1, n + 1)],
        "age": age, "sex": sex, "region": region,
        "family_history": family_history, "bmi": np.round(bmi, 2),
        "waist_circumference": np.round(waist_circumference, 1),
        "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
        "physical_activity": physical_activity,
        "sedentary_hours": np.round(sedentary_hours, 1),
        "diet_quality": diet_quality,
        "sugary_drinks_weekly": sugary_drinks_weekly,
        "smoking_status": smoking_status, "alcohol_frequency": alcohol_frequency,
        "sleep_hours": np.round(sleep_hours, 1),
        "gestational_diabetes_history": gestational,
        "pcos_history": pcos,
        "hypertension_history": hypertension_history,
        "cardiovascular_history": cardiovascular_history,
        "hba1c": np.round(hba1c, 2),
        "fasting_glucose": np.round(fasting_glucose, 1),
        "ogtt_2hr": np.round(ogtt_2hr, 1),
        "total_cholesterol": np.round(total_cholesterol, 1),
        "hdl": np.round(hdl, 1), "ldl": np.round(ldl, 1),
        "triglycerides": np.round(triglycerides, 1),
        "creatinine": np.round(creatinine, 2),
        "metabolic_risk_score": np.round(metabolic_risk_score, 2),
        "diabetes_status": diabetes_status.astype(int)
    })

    # Random missingness rates for selected measurements; structural NA remains.
    missing_rates = {
        "waist_circumference": 0.035, "physical_activity": 0.025,
        "diet_quality": 0.020, "sleep_hours": 0.025,
        "hba1c": 0.075, "fasting_glucose": 0.055,
        "ogtt_2hr": 0.12, "total_cholesterol": 0.045,
        "hdl": 0.045, "ldl": 0.045, "triglycerides": 0.055,
        "creatinine": 0.035
    }
    for col, rate in missing_rates.items():
        mask = rng.random(n) < rate
        frame.loc[mask, col] = np.nan

    metadata = {
        "dataset_name": "MedRisk Synthetic Diabetes Risk Dataset",
        "version": "1.0.0",
        "seed": int(seed),
        "records": int(n),
        "columns": int(frame.shape[1]),
        "target_prevalence_design": float(target_prevalence),
        "observed_positive_rate": float(frame["diabetes_status"].mean()),
        "generation_intercept": float(intercept),
        "missingness_rates": {
            column: float(rate)
            for column, rate in missing_rates.items()
        },
        "model_a_features": MODEL_A_FEATURES,
        "model_b_features": MODEL_B_FEATURES,
        "excluded_from_model_inputs": [
            "patient_id",
            "metabolic_risk_score",
            "diabetes_status"
        ],
        "synthetic_notice": (
            "All records and labels are synthetic. "
            "This dataset is not clinically validated and must not be used "
            "for diagnosis, treatment, or clinical decision-making."
        )
    }

    return frame, metadata

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path("data/raw/medrisk_synthetic_diabetes.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("metadata/generation_metadata.json"))
    args = parser.parse_args()

    df, metadata = generate_dataset(n=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    args.metadata.write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(df):,} rows x {len(df.columns)} columns to {args.out}")
    print(f"Observed synthetic positive rate: {df['diabetes_status'].mean():.3%}")

if __name__ == "__main__":
    main()
