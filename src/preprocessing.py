"""
preprocessing.py
Loads the dataset, splits into train/test, and scales features.
Reusable: the same scaler fitted here is what predict.py will load
later, so live predictions get identical preprocessing to training.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def load_and_preprocess(csv_path="data/breast_cancer.csv", test_size=0.2, random_state=42):
    df = pd.read_csv(csv_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    # Split BEFORE scaling -- scaler must never see test data during fit,
    # or we leak test-set information into training (data leakage).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on train only
    X_test_scaled = scaler.transform(X_test)          # transform only on test

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess()

    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    print(f"Training set class distribution:\n{y_train.value_counts()}")
    print(f"Test set class distribution:\n{y_test.value_counts()}")

    # Save the fitted scaler so predict.py can reuse it later
    joblib.dump(scaler, "models/scaler.pkl")
    print("\nScaler saved to models/scaler.pkl")