"""Streamlit page: enter customer details, see the churn risk."""
import joblib
import pandas as pd
import streamlit as st
 
model = joblib.load("churn_model.joblib")
 
st.title("Customer churn predictor")
st.write("Enter a customer's details to estimate whether they may leave.")
 
yes_no_na = ["No", "Yes", "No internet service"]
customer = {
    "tenure": st.slider("Months as a customer", 0, 72, 12),
    "MonthlyCharges": st.slider("Monthly charges", 18.0, 120.0, 70.0),
    "Contract": st.selectbox("Contract", ["Month-to-month", "One year", "Two year"]),
    "InternetService": st.selectbox("Internet service", ["DSL", "Fiber optic", "No"]),
    "PaymentMethod": st.selectbox("Payment method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"]),
    "TechSupport": st.selectbox("Tech support", yes_no_na),
    "OnlineSecurity": st.selectbox("Online security", yes_no_na),
    "PaperlessBilling": st.selectbox("Paperless billing", ["Yes", "No"]),
}
 
if st.button("Predict churn risk"):
    score = model.predict_proba(pd.DataFrame([customer]))[0, 1]
    st.metric("Churn risk score", f"{score:.0%}")
    if score >= 0.5:
        st.warning("Likely to leave. Consider a retention offer.")
    else:
        st.success("Likely to stay.")
 
