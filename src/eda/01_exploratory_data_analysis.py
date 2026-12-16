
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/medrisk_synthetic_diabetes.csv")

# Basic inspection
print("Dataset Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all").T)

# Missing values
missing = df.isnull().sum().sort_values(ascending=False)

print("\nMissing Values:")
print(missing[missing > 0])

# Duplicate records
print("Duplicate Rows:", df.duplicated().sum())

# Target distribution
print("\nTarget Distribution:")
print(df["diabetes_status"].value_counts())

print("\nTarget Percentage:")
print(df["diabetes_status"].value_counts(normalize=True) * 100) # type: ignore