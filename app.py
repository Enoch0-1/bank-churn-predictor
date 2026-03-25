import streamlit as st
import pandas as pd
import pickle
import numpy as np

# 1. Load the saved model and scaler
# Ensure these files are in the same folder as this script!
try:
    model = pickle.load(open('churn_model.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
except FileNotFoundError:
    st.error("Error: 'churn_model.pkl' or 'scaler.pkl' not found. Please run your Jupyter Notebook first.")

# Page Configuration
st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦", layout="wide")

st.title("🏦 Bank Customer Churn Predictor")
st.markdown("---")
st.write("Enter customer details to analyze the risk of them leaving the bank.")

# 2. Input Section (Two Columns)
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 18, 100, 35)
    credit_score = st.number_input("Credit Score", 300, 850, 600)
    balance = st.number_input("Account Balance ($)", 0.0, 250000.0, 50000.0)
    tenure = st.slider("Tenure (Years with bank)", 0, 10, 5)
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=0)

with col2:
    salary = st.number_input("Estimated Salary ($)", 0.0, 200000.0, 75000.0)
    has_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
    is_active = st.selectbox("Is Active Member?", ["Yes", "No"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    location = st.selectbox("Location", ["France", "Germany", "Spain"])

# 3. Data Processing Logic
has_card_val = 1 if has_card == "Yes" else 0
is_active_val = 1 if is_active == "Yes" else 0
male_flag = 1 if gender == "Male" else 0
ger_flag = 1 if location == "Germany" else 0
spa_flag = 1 if location == "Spain" else 0

# Feature order MUST match your X_train columns exactly
input_data = np.array([[credit_score, age, tenure, balance, num_products, has_card_val, is_active_val, salary, ger_flag, spa_flag, male_flag]])

st.markdown("---")

# 4. Predict Button and Results Display
if st.button("Analyze Customer Risk"):
    # Scale the inputs
    scaled_data = scaler.transform(input_data)
    
    # Get probabilities [Stay, Exit]
    # .flatten() ensures we get a simple 1D array to work with
    probs = model.predict_proba(scaled_data).flatten()
    stay_chance = probs[0]
    churn_chance = probs[1]

    # Create layout for results
    res_col1, res_col2 = st.columns(2)
    
    with res_col1:
        st.subheader("Analysis Result")
        if churn_chance >= 0.30:
            st.error(f"⚠️ **HIGH RISK**")
            st.write(f"The probability of this customer leaving is **{churn_chance:.1%}**.")
        else:
            st.success(f"✅ **LOW RISK**")
            st.write(f"The probability of this customer leaving is only **{churn_chance:.1%}**.")
        
        st.info(f"Model Confidence: **{max(stay_chance, churn_chance):.1%}**")

    with res_col2:
        st.subheader("Probability Breakdown")
        # Prepare data for the chart
        chart_df = pd.DataFrame({
            'Status': ['Stay', 'Churn'],
            'Probability (%)': [stay_chance * 100, churn_chance * 100]
        })
        # Render the bar chart
        st.bar_chart(chart_df.set_index('Status'))

st.markdown("---")
st.caption("Developed by Enoch | Data Science Portfolio Project")
