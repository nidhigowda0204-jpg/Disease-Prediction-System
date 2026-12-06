
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.model_selection import train_test_split


# ---------------- LOAD TRAINED MODELS ----------------

diabetes_model = joblib.load("models/diabetes_model.pkl")
heart_model = joblib.load("models/heart_model.pkl")


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Healthcare Analytics",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Disease Prediction System")

st.write(
    "A Machine Learning based Healthcare Analytics "
    "and Disease Prediction Application"
)

st.info(
    "Educational prototype only. Predictions are not "
    "medical diagnoses and should not guide treatment."
)


# ---------------- NAVIGATION ----------------

disease = st.sidebar.selectbox(
    "Choose Module",
    [
        "Diabetes Prediction",
        "Heart Disease Prediction",
        "Model Performance Dashboard"
    ]
)


# ====================================================
#                  DIABETES MODULE
# ====================================================

if disease == "Diabetes Prediction":

    st.header("Diabetes Prediction")
    st.write("Enter the dataset features below.")

    with st.form("diabetes_form"):

        col1, col2 = st.columns(2)

        with col1:
            pregnancies = st.number_input(
                "Pregnancies", 0, 20, 0
            )

            glucose = st.number_input(
                "Glucose", 0.0, 300.0, 100.0
            )

            bp = st.number_input(
                "Blood Pressure", 0.0, 200.0, 70.0
            )

            skin = st.number_input(
                "Skin Thickness", 0.0, 100.0, 20.0
            )

        with col2:
            insulin = st.number_input(
                "Insulin", 0.0, 1000.0, 80.0
            )

            bmi = st.number_input(
                "BMI", 0.0, 80.0, 25.0
            )

            dpf = st.number_input(
                "Diabetes Pedigree Function",
                0.0, 3.0, 0.5
            )

            age = st.number_input(
                "Age", 1, 120, 30
            )

        submitted = st.form_submit_button(
            "Predict Diabetes"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": bp,
            "SkinThickness": skin,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age
        }])

        prediction = diabetes_model.predict(input_data)[0]

        st.subheader("Model Output")

        if prediction == 1:
            st.warning(
                "The model classified this input "
                "in its diabetes-positive class."
            )
        else:
            st.success(
                "The model classified this input "
                "in its diabetes-negative class."
            )


# ====================================================
#                HEART DISEASE MODULE
# ====================================================

elif disease == "Heart Disease Prediction":

    st.header("Heart Disease Prediction")
    st.write("Enter the required dataset features below.")

    with st.form("heart_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age", 1, 120, 45
            )

            sex = st.selectbox(
                "Sex (dataset code)",
                [0, 1],
                format_func=lambda x:
                "Female (0)" if x == 0 else "Male (1)"
            )

            cp = st.selectbox(
                "Chest Pain Type",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Typical angina",
                    2: "Atypical angina",
                    3: "Non-anginal pain",
                    4: "Asymptomatic"
                }[x]
            )

            trestbps = st.number_input(
                "Resting Blood Pressure",
                50.0, 250.0, 120.0
            )

            chol = st.number_input(
                "Serum Cholesterol",
                50.0, 700.0, 200.0
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                [0, 1]
            )

            restecg = st.selectbox(
                "Resting ECG",
                [0, 1, 2]
            )

        with col2:
            thalach = st.number_input(
                "Maximum Heart Rate Achieved",
                50.0, 250.0, 150.0
            )

            exang = st.selectbox(
                "Exercise Induced Angina",
                [0, 1]
            )

            oldpeak = st.number_input(
                "ST Depression",
                0.0, 10.0, 1.0
            )

            slope = st.selectbox(
                "Slope of Peak Exercise ST Segment",
                [1, 2, 3]
            )

            ca = st.selectbox(
                "Number of Major Vessels",
                [0, 1, 2, 3]
            )

            thal = st.selectbox(
                "Thal",
                [3, 6, 7],
                format_func=lambda x: {
                    3: "Normal",
                    6: "Fixed defect",
                    7: "Reversible defect"
                }[x]
            )

        submitted = st.form_submit_button(
            "Predict Heart Disease"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }])

        prediction = heart_model.predict(input_data)[0]

        st.subheader("Model Output")

        if prediction == 1:
            st.warning(
                "The model classified this input "
                "in its heart-disease-positive class."
            )
        else:
            st.success(
                "The model classified this input "
                "in its heart-disease-negative class."
            )


# ====================================================
#             MODEL PERFORMANCE DASHBOARD
# ====================================================

elif disease == "Model Performance Dashboard":

    st.header("📊 Model Performance Dashboard")

    st.write(
        "Evaluation of trained machine learning models "
        "using test datasets."
    )

    # ---------------- DIABETES EVALUATION ----------------

    diabetes = pd.read_csv("datasets/diabetes.csv")

    zero_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    diabetes[zero_columns] = diabetes[zero_columns].replace(
        0, np.nan
    )

    X_d = diabetes.drop("Outcome", axis=1)
    y_d = diabetes["Outcome"]

    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
        X_d, y_d,
        test_size=0.20,
        random_state=42,
        stratify=y_d
    )

    diabetes_predictions = diabetes_model.predict(X_test_d)

    # ---------------- HEART EVALUATION ----------------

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
        X_h, y_h,
        test_size=0.20,
        random_state=42,
        stratify=y_h
    )

    heart_predictions = heart_model.predict(X_test_h)

    # ---------------- METRICS FUNCTION ----------------

    def display_metrics(name, actual, predicted):

        st.subheader(name)

        accuracy = accuracy_score(actual, predicted)

        precision = precision_score(
            actual, predicted, zero_division=0
        )

        recall = recall_score(
            actual, predicted, zero_division=0
        )

        f1 = f1_score(
            actual, predicted, zero_division=0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        col2.metric("Precision", f"{precision * 100:.2f}%")
        col3.metric("Recall", f"{recall * 100:.2f}%")
        col4.metric("F1 Score", f"{f1 * 100:.2f}%")

        matrix = confusion_matrix(
            actual, predicted, labels=[0, 1]
        )

        st.write("Confusion Matrix")

        matrix_df = pd.DataFrame(
            matrix,
            index=["Actual Negative", "Actual Positive"],
            columns=["Predicted Negative", "Predicted Positive"]
        )

        st.dataframe(matrix_df)

        st.write("Confusion Matrix Visualization")
        st.bar_chart(matrix_df)

    # ---------------- DISPLAY RESULTS ----------------

    display_metrics(
        "🩺 Diabetes Prediction Model",
        y_test_d,
        diabetes_predictions
    )

    st.divider()

    display_metrics(
        "❤️ Heart Disease Prediction Model",
        y_test_h,
        heart_predictions
    )
        # ---------------- MODEL COMPARISON ----------------

    st.divider()

    st.subheader("📈 Model Comparison")

    comparison_data = pd.DataFrame({
        "Model": ["Diabetes", "Heart Disease"],
        "Accuracy": [
            accuracy_score(y_test_d, diabetes_predictions) * 100,
            accuracy_score(y_test_h, heart_predictions) * 100
        ],
        "Precision": [
            precision_score(y_test_d, diabetes_predictions) * 100,
            precision_score(y_test_h, heart_predictions) * 100
        ],
        "Recall": [
            recall_score(y_test_d, diabetes_predictions) * 100,
            recall_score(y_test_h, heart_predictions) * 100
        ],
        "F1 Score": [
            f1_score(y_test_d, diabetes_predictions) * 100,
            f1_score(y_test_h, heart_predictions) * 100
        ]
    })

    st.dataframe(
        comparison_data.set_index("Model").round(2)
    )

    st.bar_chart(
        comparison_data.set_index("Model")
    )

    st.warning(
        "These results are for academic evaluation only. "
        "They do not establish clinical reliability."
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "BE Major Project | Machine Learning in Healthcare Analytics"
)
