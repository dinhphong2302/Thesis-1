import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ================= LOAD MODEL =================
preprocessor = joblib.load("outputs/preprocessor.joblib")
model = joblib.load("outputs/best_xgb.joblib")  
boruta_mask = joblib.load("outputs/boruta_mask.joblib")
st.set_page_config(page_title="Churn Prediction Demo", layout="centered")
st.title("📉 Customer Churn Prediction (FinTech Demo)")

st.write("Nhập thông tin khách hàng để dự đoán khả năng **churn**")

# ================= USER INPUT =================
Age = st.slider("Age", 18, 90, 40)
CreditScore = st.slider("Credit Score", 300, 900, 650)
Tenure = st.slider("Tenure (years)", 0, 10, 3)
Balance = st.number_input("Account Balance", 0.0, 300000.0, 50000.0)
EstimatedSalary = st.number_input("Estimated Salary", 0.0, 200000.0, 60000.0)
NumOfProducts = st.selectbox("Number of Products", [1, 2, 3, 4])
HasCrCard = st.selectbox("Has Credit Card", [0, 1])
IsActiveMember = st.selectbox("Is Active Member", [0, 1])
Gender = st.selectbox("Gender", ["Male", "Female"])
Geography = st.selectbox("Geography", ["France", "Germany", "Spain"])

# ================= FEATURE ENGINEERING =================
def add_engineered_features(df):
    df = df.copy()

    df["balance_salary_ratio"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    df["balance_zero"] = (df["Balance"] == 0).astype(int)
    df["products_per_tenure"] = df["NumOfProducts"] / (df["Tenure"] + 1)
    df["active_products"] = df["IsActiveMember"] * df["NumOfProducts"]

    df["age_group"] = pd.cut(
        df["Age"],
        bins=[0, 30, 40, 50, 60, 100],
        labels=[0, 1, 2, 3, 4]
    )

    df["germany_inactive"] = (
        (df["Geography"] == "Germany") &
        (df["IsActiveMember"] == 0)
    ).astype(int)

    df["high_salary_low_balance"] = (
        (df["EstimatedSalary"] > 75000) &
        (df["Balance"] < 20000)
    ).astype(int)

    return df

# ================= PREDICTION =================
if st.button("🔮 Predict Churn Risk"):
    input_df = pd.DataFrame([{
        "CreditScore": CreditScore,
        "Age": Age,
        "Tenure": Tenure,
        "Balance": Balance,
        "NumOfProducts": NumOfProducts,
        "EstimatedSalary": EstimatedSalary,
        "HasCrCard": HasCrCard,
        "IsActiveMember": IsActiveMember,
        "Gender": Gender,
        "Geography": Geography
    }])

    input_df = add_engineered_features(input_df)

    X_full = preprocessor.transform(input_df)
    X_input = X_full[:, boruta_mask]   
    churn_prob = model.predict_proba(X_input)[0, 1]


    st.subheader("📊 Prediction Result")
    st.metric("Churn Probability", f"{churn_prob:.2%}")

    # Risk level
    if churn_prob >= 0.65:
        st.error("🚨 High churn risk – Immediate retention action recommended")
    elif churn_prob >= 0.4:
        st.warning("⚠️ Medium churn risk – Monitor customer closely")
    else:
        st.success("✅ Low churn risk – Customer likely to stay")

    st.caption("Model: Tuned XGBoost | Features: Behavioral + Demographic")
