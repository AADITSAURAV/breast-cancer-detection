"""
find_demo_examples.py
One-off script: finds one clearly-benign and one clearly-malignant example
from the test set (correctly predicted with high confidence) to hardcode
into the Streamlit app's demo buttons.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/breast_cancer.csv")
X = df.drop(columns=["target"])
y = df["target"]
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = joblib.load("models/final_pipeline.pkl")
probabilities = pipeline.predict_proba(X_test)

X_test_reset = X_test.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)

# Find the most confidently-correct benign example
benign_mask = y_test_reset == 1
benign_probs = probabilities[benign_mask, 1]
best_benign_idx = X_test_reset[benign_mask].index[benign_probs.argmax()]

# Find the most confidently-correct malignant example
malignant_mask = y_test_reset == 0
malignant_probs = probabilities[malignant_mask, 0]
best_malignant_idx = X_test_reset[malignant_mask].index[malignant_probs.argmax()]

print("=== BENIGN EXAMPLE ===")
print(f"Confidence: {probabilities[best_benign_idx, 1]*100:.1f}%")
benign_values = X_test_reset.iloc[best_benign_idx].to_dict()
print(benign_values)

print("\n=== MALIGNANT EXAMPLE ===")
print(f"Confidence: {probabilities[best_malignant_idx, 0]*100:.1f}%")
malignant_values = X_test_reset.iloc[best_malignant_idx].to_dict()
print(malignant_values)