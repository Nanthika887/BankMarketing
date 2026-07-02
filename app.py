import streamlit as st
import joblib
import numpy as np

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Title
st.title("🏦 Bank Spending Prediction App")

st.write("Enter the customer details below:")

# User Inputs
spending = st.number_input("Spending", min_value=0.0)
advance_payments = st.number_input("Advance Payments", min_value=0.0)
probability_of_full_payment = st.number_input(
    "Probability of Full Payment",
    min_value=0.0,
    max_value=1.0,
)
current_balance = st.number_input("Current Balance", min_value=0.0)
credit_limit = st.number_input("Credit Limit", min_value=0.0)
min_payment_amt = st.number_input("Minimum Payment Amount", min_value=0.0)

# Predict Button
if st.button("Predict"):

    input_data = np.array([[
        spending,
        advance_payments,
        probability_of_full_payment,
        current_balance,
        credit_limit,
        min_payment_amt
    ]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    st.success(
        f"Predicted Max Spent in Single Shopping: {prediction[0]:.2f}"
    )