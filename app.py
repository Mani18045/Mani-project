import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ------------------------------
# Load trained models
# ------------------------------

rf_model = joblib.load("random_forest_bearing_model.pkl")
xgb_model = joblib.load("xgboost_bearing_model.pkl")

# ------------------------------
# Page config
# ------------------------------

st.set_page_config(
    page_title="Bearing Life Predictor",
    page_icon="⚙️",
    layout="centered"
)

st.title("⚙️ Predictive Bearing Life System")
st.write("Enter sensor values to estimate **bearing life (hours)**")

st.divider()

# ------------------------------
# Input Fields
# ------------------------------

temperature = st.number_input("Temperature (°C)", 0.0, 200.0, 60.0)

lubrication = st.slider(
    "Lubrication Quality",
    0.0, 1.0, 0.7
)

vibration = st.number_input(
    "Vibration Amplitude (m/s²)",
    0.0, 10.0, 1.2
)

Radial_Load_kN = st.number_input(
    "Radial Load",
    0.0, 50.0, 2.0
)

kurtosis = st.number_input(
    "Kurtosis",
    0.0, 10.0, 3.0
)

st.divider()

# ------------------------------
# Prediction Button
# ------------------------------

if st.button("Predict Bearing Life 🚀"):

    # Create dataframe
    input_data = pd.DataFrame({
        "Radial_Load_kN":[Radial_Load_kN],
        "Temperature_C":[temperature],
        "Lubrication_Quality":[lubrication],
        "Vibration_Amplitude_m/s2":[vibration],
        "Kurtosis":[kurtosis]
    })

    # Model predictions
    rf_prediction = rf_model.predict(input_data)[0]
    xgb_prediction = xgb_model.predict(input_data)[0]

    # Display results
    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Random Forest Prediction", f"{rf_prediction:.2f} hours")

    with col2:
        st.metric("XGBoost Prediction", f"{xgb_prediction:.2f} hours")

    # Automatic comparison
    if xgb_prediction > rf_prediction:
        best_model = "XGBoost"
        best_value = xgb_prediction
    else:
        best_model = "Random Forest"
        best_value = rf_prediction

    st.success(
        f"Best Prediction Model: **{best_model}** → Estimated Life: **{best_value:.2f} hours**"
    )

    # Confetti animation 🎉
    st.balloons()

st.divider()

st.caption("AI Predictive Maintenance Demo | Bearing Life Estimation")