
from pathlib import Path

import pandas as pd
import pytest

import sys
from src.modeling.feature_config import (
    MODEL_A_FEATURES,
    MODEL_B_FEATURES,
    FORBIDDEN_FEATURES,
    LAB_FEATURES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw"/ "medrisk_synthetic_diabetes.csv"


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA_PATH)


def test_medrisk_dataset(df):
    assert df.shape == (20000, 30)
    assert "diabetes_status" in df.columns
    assert set(df["diabetes_status"].unique()) == {0, 1}
    assert df["patient_id"].is_unique


def test_no_duplicate_records(df):
    assert not df.duplicated().any()


def test_target_prevalence(df):
    prevalence = df["diabetes_status"].mean()

    assert 0.18 <= prevalence <= 0.22


def test_sex_specific_missingness(df):
    male_records = df["sex"].str.lower() == "male"
    female_records = df["sex"].str.lower() == "female"

    female_only_columns = [
        "gestational_diabetes_history",
        "pcos_history",
    ]

    for column in female_only_columns:
        assert df.loc[male_records, column].isna().all()
        assert df.loc[female_records, column].notna().all()


def test_numerical_ranges(df):
    valid_ranges = {
        "age": (18, 80),
        "bmi": (16, 48),
        "waist_circumference": (55, 145),
        "systolic_bp": (85, 210),
        "diastolic_bp": (45, 125),
        "sedentary_hours": (1, 14),
        "sugary_drinks_weekly": (0, 25),
        "sleep_hours": (3.5, 10.5),
        "hba1c": (4, 13.5),
        "fasting_glucose": (55, 300),
        "ogtt_2hr": (65, 400),
        "total_cholesterol": (90, 360),
        "hdl": (15, 110),
        "ldl": (25, 280),
        "triglycerides": (35, 600),
        "creatinine": (0.25, 4),
    }

    for column, (minimum, maximum) in valid_ranges.items():
        values = df[column].dropna()

        assert values.between(minimum, maximum).all(), (
            f"{column} contains values outside {minimum}–{maximum}"
        )


def test_categorical_values(df):
    valid_categories = {
        "sex": {"Female", "Male"},
        "physical_activity": {"Low", "Moderate", "High"},
        "diet_quality": {"Poor", "Average", "Good"},
        "smoking_status": {"Never", "Former", "Current"},
        "alcohol_frequency": {"Never", "Occasional", "Frequent"},
    }

    for column, allowed_values in valid_categories.items():
        actual_values = set(df[column].dropna().unique())

        assert actual_values.issubset(allowed_values), (
            f"Unexpected values in {column}: "
            f"{actual_values - allowed_values}"
        )


def test_binary_columns(df):
    binary_columns = [
        "family_history",
        "gestational_diabetes_history",
        "pcos_history",
        "hypertension_history",
        "cardiovascular_history",
        "diabetes_status",
    ]


    for column in binary_columns:
        actual_values = set(df[column].dropna().unique())

        assert actual_values.issubset({0, 1}), (
            f"Unexpected values in {column}: {actual_values}"
        )

def test_model_feature_definitions():
    assert len(MODEL_A_FEATURES) == 19
    assert len(MODEL_B_FEATURES) == 27

    assert set(MODEL_A_FEATURES).isdisjoint(FORBIDDEN_FEATURES)
    assert set(MODEL_B_FEATURES).isdisjoint(FORBIDDEN_FEATURES)

    assert set(MODEL_B_FEATURES) - set(MODEL_A_FEATURES) == set(LAB_FEATURES)


def test_model_features_exist_in_dataset(df):
    assert set(MODEL_A_FEATURES).issubset(df.columns)
    assert set(MODEL_B_FEATURES).issubset(df.columns)


def test_missingness_columns(df):
    expected_missingness = {
        "waist_circumference": 0.035,
        "physical_activity": 0.025,
        "diet_quality": 0.020,
        "sleep_hours": 0.025,
        "hba1c": 0.075,
        "fasting_glucose": 0.055,
        "ogtt_2hr": 0.120,
        "total_cholesterol": 0.045,
        "hdl": 0.045,
        "ldl": 0.045,
        "triglycerides": 0.055,
        "creatinine": 0.035,
    }

    # No unexpected missing values in other columns.
    allowed_missing_columns = set(expected_missingness) | {
        "gestational_diabetes_history",
        "pcos_history",
    }

    actual_missing_columns = set(
        df.columns[df.isna().any()]
    )

    assert actual_missing_columns == allowed_missing_columns

    # Check that actual rates are reasonably close
    # to configured probabilities.
    for column, expected_rate in expected_missingness.items():
        actual_rate = df[column].isna().mean()

        assert abs(actual_rate - expected_rate) <= 0.015, (
            f"{column}: expected approximately "
            f"{expected_rate:.1%}, got {actual_rate:.2%}"
        )

from src.data_generation.generate_dataset import generate_dataset
def test_generator_reproducibility():
    df1, metadata1 = generate_dataset(n=1000, seed=42)
    df2, metadata2 = generate_dataset(n=1000, seed=42)

    pd.testing.assert_frame_equal(df1, df2)

    assert metadata1 == metadata2