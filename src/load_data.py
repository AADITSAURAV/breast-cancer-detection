"""
load_data.py
Loads the Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn,
converts it to a DataFrame, saves it as a CSV, and prints an inspection
summary.

Source: UCI Machine Learning Repository -- Breast Cancer Wisconsin
(Diagnostic) Data Set. Accessed here via sklearn.datasets.load_breast_cancer,
which bundles a copy of the same data for convenience.
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer

# Load the raw dataset object from scikit-learn
raw = load_breast_cancer()

# Build a DataFrame: feature columns + a 'target' column
df = pd.DataFrame(raw.data, columns=raw.feature_names)
df["target"] = raw.target  # 0 = malignant, 1 = benign

# Save as a real, visible CSV file
df.to_csv("data/breast_cancer.csv", index=False)
print("Saved dataset to data/breast_cancer.csv\n")

# --- Inspection ---
print(f"Dataset shape: {df.shape}")
print(f"\nTarget classes: {dict(zip(raw.target_names, [0, 1]))}")
print(f"(0 = malignant, 1 = benign)")

print(f"\nColumn names:\n{list(df.columns)}")

print(f"\nMissing values per column:\n{df.isnull().sum().sum()} total missing values")

print(f"\nDuplicate rows: {df.duplicated().sum()}")

print(f"\nClass distribution:\n{df['target'].value_counts()}")
print(f"\nClass distribution (%):\n{df['target'].value_counts(normalize=True) * 100}")