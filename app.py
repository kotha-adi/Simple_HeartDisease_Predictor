import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Simple HeartDisease Risk Predictor", page_icon="❤️", layout="wide")

# Load model and scaler
model = joblib.load("heart_knn_model.pkl")
scaler = joblib.load("heart_scaler.pkl")

st.markdown("""
    <h1 style='text-align:center; color:#e63946;'>
        ❤️ Simple HeartDisease Risk Predictor
    </h1>
    <p style='text-align:center; font-size:18px;'>
        AI-powered model that predicts the risk of heart disease based on medical data.
    </p>
""", unsafe_allow_html=True)

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🔹 Manual Prediction", "🔹 Bulk Prediction (CSV)"])

# Manual Prediction
if page == "🔹 Manual Prediction":
    st.subheader("Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 120, 45)
        sex = st.selectbox("Sex (1=Male, 0=Female)", [1, 0])
        cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
        trestbps = st.number_input("Resting Blood Pressure", 50, 250, 120)
        chol = st.number_input("Cholesterol Level", 80, 600, 230)
        fbs = st.selectbox("Fasting Blood Sugar > 120 (1=Yes,0=No)", [1, 0])

    with col2:
        restecg = st.selectbox("Resting ECG Result (0-2)", [0, 1, 2])
        thalach = st.number_input("Max Heart Rate Achieved", 50, 250, 150)
        exang = st.selectbox("Exercise Induced Angina (1=Yes,0=No)", [1, 0])
        oldpeak = st.number_input("ST Depression", 0.0, 10.0, 1.0)
        slope = st.selectbox("Slope (0-2)", [0, 1, 2])
        ca = st.selectbox("Major Vessels Colored (0-3)", [0, 1, 2, 3])
        thal = st.selectbox("Thal (1=Normal,2=Fixed Defect,3=Reversible Defect)", [1, 2, 3])

    if st.button("Predict Risk ❤️"):
        input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                                thalach, exang, oldpeak, slope, ca, thal]])
        scaled = scaler.transform(input_data)
        prediction = model.predict(scaled)[0]

        if prediction == 1:
            st.error("⚠️ High risk of Heart Disease detected")
        else:
            st.success("🟢 Low risk of Heart Disease detected")

# Bulk Prediction
elif page == "🔹 Bulk Prediction (CSV)":
    st.subheader("Upload CSV to Predict Heart Disease Risk for Multiple Patients")
    st.write("CSV must include the 13 columns used in the heart dataset.")

    file = st.file_uploader("Upload CSV file", type=["csv"])
    if file:
        df = pd.read_csv(file)
        st.write("Preview:")
        st.dataframe(df.head())

        scaled_bulk = scaler.transform(df)
        preds = model.predict(scaled_bulk)
        df["PredictedRisk"] = preds

        st.write("Prediction Completed:")
        st.dataframe(df)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("📥 Download Results CSV", csv, "heart_disease_predictions.csv", "text/csv")
