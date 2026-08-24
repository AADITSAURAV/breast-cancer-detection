"""
train.py
Trains and evaluates a Logistic Regression classifier on the breast
cancer dataset. Uses the reusable preprocessing pipeline so predict.py
can later apply identical preprocessing to new data.
"""

from preprocessing import load_and_preprocess
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, recall_score, confusion_matrix,
                              roc_auc_score, classification_report)
import joblib

X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess()

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # probability of class 1 (benign)

print("=== Logistic Regression Results ===\n")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, y_proba):.4f}")

print(f"\nConfusion Matrix (rows=actual, cols=predicted, order=[malignant, benign]):")
print(confusion_matrix(y_test, y_pred))

print(f"\nFull Classification Report:")
print(classification_report(y_test, y_pred, target_names=["malignant", "benign"]))

# The single most clinically relevant number for this kind of project: did
# we catch the actual malignant cases? A missed one (false negative) is far
# costlier than a false alarm on a benign one -- important to highlight even
# though this is only an educational demonstration, not a real diagnostic tool.
malignant_recall = recall_score(y_test, y_pred, pos_label=0)
print(f"\nMalignant recall (sensitivity): {malignant_recall:.4f}")
print("-> Fraction of actual malignant tumors the model correctly caught.")

joblib.dump(model, "models/logistic_regression.pkl")
print("\nModel saved to models/logistic_regression.pkl")