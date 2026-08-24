"""
train_rf.py
Trains and evaluates a Random Forest classifier on the breast cancer
dataset, using the same preprocessing pipeline as Logistic Regression
so the comparison is fair (identical train/test split).
"""

from preprocessing import load_and_preprocess
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, recall_score, confusion_matrix,
                              roc_auc_score, classification_report)
import joblib

X_train, X_test, y_train, y_test, scaler, feature_names = load_and_preprocess()

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("=== Random Forest Results ===\n")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, y_proba):.4f}")

print(f"\nConfusion Matrix (rows=actual, cols=predicted, order=[malignant, benign]):")
print(confusion_matrix(y_test, y_pred))

print(f"\nFull Classification Report:")
print(classification_report(y_test, y_pred, target_names=["malignant", "benign"]))

malignant_recall = recall_score(y_test, y_pred, pos_label=0)
print(f"\nMalignant recall (sensitivity): {malignant_recall:.4f}")

# Bonus: which features the model relied on most -- useful talking point
importances = model.feature_importances_
top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]
print(f"\nTop 10 most important features:")
for name, importance in top_features:
    print(f"  {name}: {importance:.4f}")

joblib.dump(model, "models/random_forest.pkl")
print("\nModel saved to models/random_forest.pkl")