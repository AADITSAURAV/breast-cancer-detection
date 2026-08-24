"""
app.py
Streamlit web app for the Breast Cancer Detection demo.
Loads the pre-trained pipeline (scaler + Logistic Regression) and lets
the user enter tumor measurements manually to get a prediction.
"""

import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Breast Cancer Detection", page_icon="🔬", layout="wide")

# --- Load model artifacts (cached so this only runs once, not on every interaction) ---
@st.cache_resource
def load_pipeline():
    pipeline = joblib.load("models/final_pipeline.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    return pipeline, feature_names

@st.cache_data
def load_test_data():
    df = pd.read_csv("data/breast_cancer.csv")
    X = df.drop(columns=["target"])
    y = df["target"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_test, y_test

pipeline, feature_names = load_pipeline()
X_test, y_test = load_test_data()

# --- Header ---
st.title("Breast Cancer Detection")
st.caption("Machine Learning Classification Demonstration")
st.warning(
    "**Disclaimer:** This is an educational machine learning demonstration only. "
    "It is NOT a medical diagnostic tool and must never be used for real clinical "
    "decisions. Always consult a qualified healthcare professional."
)

st.divider()

# Reasonable default/typical values so the form isn't just zeros
default_values = {
    "mean radius": 14.0, "mean texture": 19.0, "mean perimeter": 92.0, "mean area": 655.0,
    "mean smoothness": 0.096, "mean compactness": 0.104, "mean concavity": 0.089,
    "mean concave points": 0.048, "mean symmetry": 0.181, "mean fractal dimension": 0.063,
    "radius error": 0.405, "texture error": 1.216, "perimeter error": 2.866, "area error": 40.3,
    "smoothness error": 0.007, "compactness error": 0.025, "concavity error": 0.032,
    "concave points error": 0.012, "symmetry error": 0.020, "fractal dimension error": 0.004,
    "worst radius": 16.3, "worst texture": 25.7, "worst perimeter": 107.3, "worst area": 880.6,
    "worst smoothness": 0.132, "worst compactness": 0.254, "worst concavity": 0.272,
    "worst concave points": 0.115, "worst symmetry": 0.290, "worst fractal dimension": 0.084,
}

# Real test-set examples the model classifies with 100% confidence -- used
# for the one-click interview demo buttons below.
DEMO_BENIGN = {'mean radius': 10.91, 'mean texture': 12.35, 'mean perimeter': 69.14, 'mean area': 363.7, 'mean smoothness': 0.08518, 'mean compactness': 0.04721, 'mean concavity': 0.01236, 'mean concave points': 0.01369, 'mean symmetry': 0.1449, 'mean fractal dimension': 0.06031, 'radius error': 0.1753, 'texture error': 1.027, 'perimeter error': 1.267, 'area error': 11.09, 'smoothness error': 0.003478, 'compactness error': 0.01221, 'concavity error': 0.01072, 'concave points error': 0.009393, 'symmetry error': 0.02941, 'fractal dimension error': 0.003428, 'worst radius': 11.37, 'worst texture': 14.82, 'worst perimeter': 72.42, 'worst area': 392.2, 'worst smoothness': 0.09312, 'worst compactness': 0.07506, 'worst concavity': 0.02884, 'worst concave points': 0.03194, 'worst symmetry': 0.2143, 'worst fractal dimension': 0.06643}

DEMO_MALIGNANT = {'mean radius': 27.42, 'mean texture': 26.27, 'mean perimeter': 186.9, 'mean area': 2501.0, 'mean smoothness': 0.1084, 'mean compactness': 0.1988, 'mean concavity': 0.3635, 'mean concave points': 0.1689, 'mean symmetry': 0.2061, 'mean fractal dimension': 0.05623, 'radius error': 2.547, 'texture error': 1.306, 'perimeter error': 18.65, 'area error': 542.2, 'smoothness error': 0.00765, 'compactness error': 0.05374, 'concavity error': 0.08055, 'concave points error': 0.02598, 'symmetry error': 0.01697, 'fractal dimension error': 0.004558, 'worst radius': 36.04, 'worst texture': 31.37, 'worst perimeter': 251.2, 'worst area': 4254.0, 'worst smoothness': 0.1357, 'worst compactness': 0.4256, 'worst concavity': 0.6833, 'worst concave points': 0.2625, 'worst symmetry': 0.2641, 'worst fractal dimension': 0.07427}

# Initialize session state for inputs so demo buttons can populate them
if "input_values" not in st.session_state:
    st.session_state.input_values = default_values.copy()

# --- Quick demo buttons ---
st.subheader("Quick Demo")
st.caption("Load a real example from the dataset for a fast, reliable live demo.")
demo_col1, demo_col2, demo_col3 = st.columns([1, 1, 2])

if demo_col1.button("Load Benign Example", use_container_width=True):
    st.session_state.input_values = DEMO_BENIGN.copy()
    for feature, value in DEMO_BENIGN.items():
        st.session_state[f"input_{feature}"] = value
    st.rerun()

if demo_col2.button("Load Malignant Example", use_container_width=True):
    st.session_state.input_values = DEMO_MALIGNANT.copy()
    for feature, value in DEMO_MALIGNANT.items():
        st.session_state[f"input_{feature}"] = value
    st.rerun()

st.divider()

# --- Manual input section ---
st.subheader("Enter Tumor Measurements")
st.caption("All values are numeric measurements derived from a digitized image of a breast mass (fine needle aspirate).")

col1, col2, col3 = st.columns(3)
columns = [col1, col2, col3]

user_input = {}
for i, feature in enumerate(feature_names):
    col = columns[i % 3]
    user_input[feature] = col.number_input(
        feature,
        value=float(st.session_state.input_values.get(feature, default_values.get(feature, 0.0))),
        format="%.4f",
        key=f"input_{feature}"
    )

st.divider()

# --- Predict button ---
if st.button("Predict", type="primary", use_container_width=True):
    input_df = pd.DataFrame([user_input])[feature_names]  # ensure correct column order

    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0]

    st.divider()
    st.subheader("Result")

    if prediction == 1:
        st.success(f"### Prediction: Benign")
        confidence = probability[1] * 100
    else:
        st.error(f"### Prediction: Malignant")
        confidence = probability[0] * 100

    st.metric("Model Confidence", f"{confidence:.1f}%")
    st.caption(
        "This confidence score reflects the model's probability estimate based on "
        "patterns in training data -- it is not a measure of medical certainty."
    )

st.divider()

# --- Model performance summary ---
st.subheader("Model Performance")
st.caption("Evaluated on a held-out test set (114 samples, 20% of the data) the model never saw during training.")

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

perf_col1, perf_col2, perf_col3 = st.columns(3)
perf_col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.1f}%")
perf_col2.metric("ROC-AUC", f"{roc_auc_score(y_test, y_proba):.4f}")

from sklearn.metrics import recall_score
malignant_recall = recall_score(y_test, y_pred, pos_label=0)
perf_col3.metric("Malignant Recall", f"{malignant_recall*100:.1f}%")

fig, ax = plt.subplots(figsize=(5, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Malignant", "Benign"], yticklabels=["Malignant", "Benign"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix (Test Set)")
st.pyplot(fig)

st.caption(
    "Malignant recall is highlighted separately because in this context a false "
    "negative (missing an actual malignant case) is far costlier than a false "
    "positive -- worth optimizing for even though this is only an educational demo."
)