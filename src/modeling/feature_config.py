
TARGET = "diabetes_status"

NUMERIC_FEATURES = [
    "age",
    "bmi",
    "waist_circumference",
    "systolic_bp",
    "diastolic_bp",
    "sedentary_hours",
    "sugary_drinks_weekly",
    "sleep_hours",
    "family_history",
    "hypertension_history",
    "cardiovascular_history",
]

CATEGORICAL_FEATURES = [
    "sex",
    "region",
    "physical_activity",
    "diet_quality",
    "smoking_status",
    "alcohol_frequency",
    "gestational_diabetes_history",
    "pcos_history",
]

LAB_FEATURES = [
    "hba1c",
    "fasting_glucose",
    "ogtt_2hr",
    "total_cholesterol",
    "hdl",
    "ldl",
    "triglycerides",
    "creatinine",
]

MODEL_A_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MODEL_B_FEATURES = MODEL_A_FEATURES + LAB_FEATURES

FORBIDDEN_FEATURES = {
    "patient_id",
    "metabolic_risk_score",
    TARGET,
}
