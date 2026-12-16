
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pointbiserialr, chi2_contingency

# Load dataset
df = pd.read_csv("data/raw/medrisk_synthetic_diabetes.csv")

TARGET = "diabetes_status"

# 1. Numeric feature correlations with the target
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

excluded = [
    "patient_id",
    "metabolic_risk_score",
    TARGET
]

features = [col for col in numeric_cols if col not in excluded]

correlation_results = []

for col in features:
    valid = df[[col, TARGET]].dropna()

    if valid[col].nunique() > 1:
        corr, p_value = pointbiserialr(
            valid[col],
            valid[TARGET]
        )

        correlation_results.append({
            "feature": col,
            "correlation": corr,
            "p_value": p_value,
            "sample_size": len(valid)
        })

correlation_df = pd.DataFrame(correlation_results)

correlation_df["abs_correlation"] = (
    correlation_df["correlation"].abs()
)

correlation_df = correlation_df.sort_values(
    "abs_correlation",
    ascending=False
)

print(correlation_df)

# 2. Visualize the strongest numeric relationships
top_features = correlation_df.head(10)["feature"].tolist()

plt.figure(figsize=(10, 6))
sns.barplot(
    data=correlation_df.head(10),
    x="correlation",
    y="feature"
)
plt.title("Top Numeric Feature Correlations with Diabetes Status")
plt.tight_layout()
plt.show()


# 3. Missing-value investigation
missing_summary = pd.DataFrame({
    "missing_count": df.isnull().sum(),
    "missing_percentage": df.isnull().mean() * 100
})

print(
    missing_summary[missing_summary["missing_count"] > 0]
    .sort_values("missing_percentage", ascending=False)
)

# Check whether missingness is structural by sex
for col in ["gestational_diabetes_history", "pcos_history"]:
    if col in df.columns:
        print(f"\n{col} missingness by sex:")
        print(
            df.groupby("sex")[col]
            .apply(lambda x: x.isnull().mean() * 100)
        )


# 4. Target distribution across categorical groups
categorical_cols = [
    "sex",
    "region",
    "family_history",
    "physical_activity",
    "diet_quality",
    "smoking_status",
    "alcohol_frequency",
    "hypertension_history",
    "cardiovascular_history"
]

for col in categorical_cols:
    print(f"\nDiabetes rate by {col}:")
    print(
        df.groupby(col, dropna=False)[TARGET]
        .agg(["count", "mean"])
        .assign(diabetes_percentage=lambda x: x["mean"] * 100)
        .drop(columns="mean")
        .sort_values("diabetes_percentage", ascending=False)
    )


# 5. Leakage audit: inspect suspicious fields
print("\nPotential leakage fields:")
print("patient_id: identifier — exclude from predictors")
print("metabolic_risk_score: latent risk-derived score — exclude")
print("HbA1c, fasting glucose, OGTT: downstream synthetic clinical measurements")
print("Model B using these labs is an information-rich comparison,")
print("not an early-screening model.")
