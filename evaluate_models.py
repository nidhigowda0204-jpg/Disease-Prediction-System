
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------- DIABETES MODEL ----------------

diabetes = pd.read_csv("datasets/diabetes.csv")

zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

diabetes[zero_columns] = diabetes[zero_columns].replace(0, np.nan)

X_d = diabetes.drop("Outcome", axis=1)
y_d = diabetes["Outcome"]

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_d, y_d, test_size=0.20,
    random_state=42, stratify=y_d
)

diabetes_model = joblib.load("models/diabetes_model.pkl")
pred_d = diabetes_model.predict(X_test_d)

# ---------------- HEART MODEL ----------------

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

heart = pd.read_csv(
    "datasets/processed.cleveland.data",
    header=None,
    names=columns,
    na_values="?"
)

heart = heart.apply(pd.to_numeric, errors="coerce")

X_h = heart.drop("target", axis=1)
y_h = (heart["target"] > 0).astype(int)

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_h, y_h, test_size=0.20,
    random_state=42, stratify=y_h
)

heart_model = joblib.load("models/heart_model.pkl")
pred_h = heart_model.predict(X_test_h)

# ---------------- DISPLAY RESULTS ----------------

def show_metrics(name, actual, predicted):
    print("\n", name)
    print("-" * 35)
    print("Accuracy:", round(accuracy_score(actual, predicted), 4))
    print("Precision:", round(precision_score(actual, predicted, zero_division=0), 4))
    print("Recall:", round(recall_score(actual, predicted, zero_division=0), 4))
    print("F1 Score:", round(f1_score(actual, predicted, zero_division=0), 4))
    print("Confusion Matrix:")
    print(confusion_matrix(actual, predicted))

show_metrics("DIABETES MODEL", y_test_d, pred_d)
show_metrics("HEART DISEASE MODEL", y_test_h, pred_h)
