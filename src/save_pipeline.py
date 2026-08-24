"""
save_pipeline.py
Bundles the fitted scaler + chosen final model (Logistic Regression --
it outperformed Random Forest on every metric, including the critical
malignant recall) into a single sklearn Pipeline, saved as one file.
This is what predict.py and the Streamlit app will load.
"""

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import joblib

df = pd.read_csv("data/breast_cancer.csv")
X = df.drop(columns=["target"])
y = df["target"]
feature_names = X.columns.tolist()

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Rebuild a pipeline that does scaling + prediction as one step
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(random_state=42, max_iter=1000))
])

pipeline.fit(X_train_raw, y_train)

accuracy = pipeline.score(X_test_raw, y_test)
print(f"Pipeline test accuracy: {accuracy:.4f}")

joblib.dump(pipeline, "models/final_pipeline.pkl")
joblib.dump(feature_names, "models/feature_names.pkl")
print("Pipeline saved to models/final_pipeline.pkl")
print("Feature names saved to models/feature_names.pkl")