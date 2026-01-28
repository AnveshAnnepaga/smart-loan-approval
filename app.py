import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ---------------------------------------
# PAGE CONFIG
# ---------------------------------------
st.set_page_config(
    page_title="Smart Loan Approval System",
    layout="wide"
)

# ---------------------------------------
# TITLE & DESCRIPTION
# ---------------------------------------
st.title("🎯 Smart Loan Approval System – Stacking Model")

st.markdown(
    """
    **This system uses a Stacking Ensemble Machine Learning model**  
    to predict whether a loan will be approved by combining  
    multiple ML models for better decision making.
    """
)

# ---------------------------------------
# LOAD TRAINED MODEL
# ---------------------------------------
with open("artifacts/loan_model.pkl", "rb") as f:
    stacking_model = pickle.load(f)

# ---------------------------------------
# EXTRACT BASE MODELS (CORRECT WAY)
# ---------------------------------------
trained_base_models = stacking_model.estimators_
base_model_names = [name for name, _ in stacking_model.estimators]
base_models = list(zip(base_model_names, trained_base_models))

# ---------------------------------------
# SIDEBAR – USER INPUTS
# ---------------------------------------
st.sidebar.header("🧾 Applicant Details")

app_income = st.sidebar.number_input(
    "Applicant Income",
    min_value=1000,
    step=500
)

co_income = st.sidebar.number_input(
    "Co-Applicant Income",
    min_value=0,
    step=500
)

loan_amount = st.sidebar.number_input(
    "Loan Amount",
    min_value=1
)

loan_term = st.sidebar.number_input(
    "Loan Amount Term (Months)",
    min_value=12,
    step=12
)

credit_history = st.sidebar.radio(
    "Credit History",
    ["Yes", "No"]
)

employment = st.sidebar.selectbox(
    "Employment Status",
    ["Salaried", "Self-Employed"]
)

property_area = st.sidebar.selectbox(
    "Property Area",
    ["Urban", "Semi-Urban", "Rural"]
)

# ---------------------------------------
# INPUT PREPROCESSING (MATCHES TRAINING)
# ---------------------------------------
credit_history_val = 1.0 if credit_history == "Yes" else 0.0
employment_val = 1 if employment == "Self-Employed" else 0

# ⚠️ EXACT 6 FEATURES USED DURING TRAINING
input_df = pd.DataFrame([[
    np.log(app_income),
    co_income,
    np.log(loan_amount),
    np.log(loan_term),
    credit_history_val,
    employment_val
]], columns=[
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Self_Employed"
])

# ---------------------------------------
# MODEL ARCHITECTURE DISPLAY
# ---------------------------------------
st.markdown("## 🧠 Stacking Model Architecture")

st.info(
    """
    **Base Models Used**
    - XGBoost  
    - K-Nearest Neighbors  
    - Decision Tree  
    - Random Forest  
    - Support Vector Machine  

    **Meta Model**
    - Logistic Regression  

    The stacking model combines predictions from multiple base models  
    and feeds them into a meta-model to produce the final decision.
    """
)

# ---------------------------------------
# PREDICTION BUTTON
# ---------------------------------------
if st.button("🔘 Check Loan Eligibility (Stacking Model)"):

    # ---------------------------------------
    # BASE MODEL PREDICTIONS
    # ---------------------------------------
    base_predictions = {}

    for name, model in base_models:
        pred = model.predict(input_df)[0]
        base_predictions[name.upper()] = "Approved" if pred == 1 else "Rejected"

    # ---------------------------------------
    # FINAL STACKING PREDICTION
    # ---------------------------------------
    final_pred = stacking_model.predict(input_df)[0]
    confidence = stacking_model.predict_proba(input_df)[0][1] * 100

    # ---------------------------------------
    # OUTPUT SECTION
    # ---------------------------------------
    st.markdown("## 📌 Prediction Result")

    if final_pred == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    # ---------------------------------------
    # BASE MODEL RESULTS
    # ---------------------------------------
    st.markdown("### 📊 Base Model Predictions")

    for model_name, result in base_predictions.items():
        st.write(f"**{model_name}** → {result}")

    # ---------------------------------------
    # FINAL DECISION SUMMARY
    # ---------------------------------------
    st.markdown("### 🧠 Final Stacking Decision")

    st.write(
        f"**Final Prediction:** {'Approved' if final_pred == 1 else 'Rejected'}"
    )
    st.write(f"📈 **Confidence Score:** {confidence:.2f}%")

    # ---------------------------------------
    # BUSINESS EXPLANATION (MANDATORY)
    # ---------------------------------------
    st.markdown("## 💼 Business Explanation")

    if final_pred == 1:
        st.write(
            f"""
            Based on the applicant’s income, loan amount, credit history,  
            and consistent positive predictions from multiple models,  
            the applicant is **likely to repay the loan**.

            Employment Status: **{employment}**  
            Property Area: **{property_area}**

            Therefore, the stacking ensemble model **approves the loan**.
            """
        )
    else:
        st.write(
            f"""
            Based on income patterns, loan burden, and combined predictions  
            from multiple models, the applicant shows **higher repayment risk**.

            Employment Status: **{employment}**  
            Property Area: **{property_area}**

            Therefore, the stacking ensemble model **rejects the loan**.
            """
        )
