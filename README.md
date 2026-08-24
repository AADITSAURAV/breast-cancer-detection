# Breast Cancer Detection — ML Classification Demo

A machine learning project that classifies breast tumor measurements as **benign** or **malignant**, built end-to-end: data exploration, preprocessing, model comparison, and an interactive Streamlit web app.

⚠️ **This is an educational demonstration only.** It is not a clinically validated diagnostic tool and must never be used for real medical decisions. Always consult a qualified healthcare professional for any real diagnostic or treatment question.

## Dataset

**Source:** [UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic) Data Set](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), accessed via `sklearn.datasets.load_breast_cancer()` and saved locally as `data/breast_cancer.csv` for transparency.

- **569 samples**, 30 numeric features + 1 target column
- Features are computed from digitized images of a fine needle aspirate (FNA) of a breast mass, describing characteristics of the cell nuclei present
- For each of 10 real physical properties (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), the dataset provides 3 statistics: **mean**, **standard error**, and **worst** (largest) value — 10 × 3 = 30 features
- **Target:** `0` = malignant, `1` = benign
- No missing values, no duplicate rows
- Class distribution: ~63% benign, ~37% malignant (moderate imbalance)

## Model Comparison

| Model | Accuracy | ROC-AUC | Malignant Recall |
|---|---:|---:|---:|
| Logistic Regression | 98.25% | 0.9954 | 97.62% |
| Random Forest | 95.61% | 0.9932 | 92.86% |

**Logistic Regression was selected as the final model** — it outperformed Random Forest on every metric, including malignant recall (the most clinically relevant number here, since a missed malignant case is far costlier than a false alarm). It's also the more interpretable choice, which matters for an educational demo.

Evaluated on a held-out test set (20% of the data, stratified split) the model never saw during training.

## Running It

```powershell
git clone https://github.com/AADITSAURAV/breast-cancer-detection.git
cd breast-cancer-detection
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Features

- Manual input for all 30 tumor measurements
- One-click demo buttons loading real, high-confidence test-set examples (benign/malignant)
- Prediction with confidence score
- In-app model performance summary (accuracy, ROC-AUC, malignant recall, confusion matrix)

## Limitations

- Trained on only 569 samples from a single source — real-world deployment would need a much larger, more diverse dataset
- No input validation for biological plausibility (e.g. the app won't reject a negative or zero tumor measurement)
- Not tested against out-of-distribution inputs or adversarial cases
- This is a supervised classification demo, not a diagnostic system — it has not undergone any clinical validation and should never be treated as one

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib · Streamlit