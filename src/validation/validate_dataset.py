"""MedRisk dataset validation checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "patient_id","age","sex","region","family_history","bmi",
    "waist_circumference","systolic_bp","diastolic_bp","physical_activity",
    "sedentary_hours","diet_quality","sugary_drinks_weekly","smoking_status",
    "alcohol_frequency","sleep_hours","gestational_diabetes_history",
    "pcos_history","hypertension_history","cardiovascular_history","hba1c",
    "fasting_glucose","ogtt_2hr","total_cholesterol","hdl","ldl",
    "triglycerides","creatinine","metabolic_risk_score","diabetes_status"
]

def validate(df: pd.DataFrame) -> dict:
    checks = {}
    def record(name, passed, detail):
        checks[name] = {"passed": bool(passed), "detail": str(detail)}

    record("exact_row_count", len(df) == 20_000, f"rows={len(df)}; expected=20000")
    record("exact_column_count", len(df.columns) == 30, f"columns={len(df.columns)}; expected=30")
    record("column_schema", list(df.columns) == EXPECTED_COLUMNS, "Column names and order match schema.")
    record("unique_patient_ids", df.patient_id.is_unique, f"unique={df.patient_id.nunique()}; rows={len(df)}")
    record("no_exact_duplicate_rows", not df.duplicated().any(), f"duplicates={int(df.duplicated().sum())}")
    record("target_binary", set(df.diabetes_status.dropna().unique()).issubset({0,1}), "Target values must be 0/1.")
    prevalence = df.diabetes_status.mean()
    record("target_prevalence_range", 0.12 <= prevalence <= 0.28, f"observed positive rate={prevalence:.3%}")
    record("age_range", df.age.between(18,80).all(), "Age must be 18–80.")
    record("bmi_range", df.bmi.dropna().between(16,48).all(), "BMI must be 16–48.")
    record("waist_range", df.waist_circumference.dropna().between(55,145).all(), "Waist must be 55–145 cm.")
    record("systolic_bp_range", df.systolic_bp.between(85,210).all(), "Systolic BP must be 85–210.")
    record("diastolic_bp_range", df.diastolic_bp.between(45,125).all(), "Diastolic BP must be 45–125.")
    record("hba1c_range", df.hba1c.dropna().between(4,13.5).all(), "HbA1c must be 4–13.5%.")
    record("fasting_glucose_range", df.fasting_glucose.dropna().between(55,300).all(), "Fasting glucose must be 55–300 mg/dL.")
    record("ogtt_range", df.ogtt_2hr.dropna().between(65,400).all(), "2h OGTT must be 65–400 mg/dL.")
    record("hdl_range", df.hdl.dropna().between(15,110).all(), "HDL must be 15–110 mg/dL.")
    record("ldl_range", df.ldl.dropna().between(25,280).all(), "LDL must be 25–280 mg/dL.")
    record("triglyceride_range", df.triglycerides.dropna().between(35,600).all(), "Triglycerides must be 35–600 mg/dL.")
    record("creatinine_range", df.creatinine.dropna().between(.25,4).all(), "Creatinine must be 0.25–4 mg/dL.")
    record("female_only_gestational_history",
           df.loc[df.sex == "Male", "gestational_diabetes_history"].isna().all(),
           "Male records must have structural NA.")
    record("female_only_pcos_history",
           df.loc[df.sex == "Male", "pcos_history"].isna().all(),
           "Male records must have structural NA.")
    # Structural NA in sex-specific history fields is expected and is not
    # counted as missing data quality failure.
    missing = df.isna().mean().sort_values(ascending=False)
    non_structural = df.drop(columns=[
        "gestational_diabetes_history", "pcos_history"
    ]).isna().mean()
    max_non_structural = float(non_structural.max())
    record("missingness_present_and_bounded",
           (max_non_structural < .20) and (max_non_structural > 0),
           f"maximum non-structural missingness={max_non_structural:.2%}; "
           f"structural NA in sex-specific history fields excluded")
    corr = df[["bmi","waist_circumference"]].corr().iloc[0,1]
    record("bmi_waist_positive_correlation", corr > .35, f"Pearson correlation={corr:.3f}") # type: ignore
    glucose_corr = df[["hba1c","fasting_glucose"]].corr().iloc[0,1]
    record("glycemic_measurements_correlated", glucose_corr > .25, f"Pearson correlation={glucose_corr:.3f}") # pyright: ignore[reportOperatorIssue]
    return {
        "passed": all(x["passed"] for x in checks.values()),
        "checks_passed": sum(x["passed"] for x in checks.values()),
        "checks_total": len(checks),
        "target_prevalence": float(prevalence),
        "missingness_by_column": {k: float(v) for k,v in missing.items()},
        "checks": checks
    }

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("data/raw/medrisk_synthetic_diabetes.csv"))
    p.add_argument("--report", type=Path, default=Path("reports/validation_report.json"))
    args = p.parse_args()
    data = pd.read_csv(args.input)
    result = validate(data)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit("Validation failed.")
