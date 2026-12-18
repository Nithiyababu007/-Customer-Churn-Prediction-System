import json
import joblib
import pandas as pd
import streamlit as st
from src.config import MODEL_PATH, METRICS_PATH, REPORT_DIR

st.set_page_config(page_title="Customer Churn Intelligence", page_icon="📊", layout="wide")
st.title("Customer Churn Prediction & Explainability")
st.caption("Educational predictive model — not a guaranteed business decision system.")
if not MODEL_PATH.exists():
    st.error("Model not found. Follow README training steps first.")
    st.stop()
model = joblib.load(MODEL_PATH)
with st.sidebar:
    st.header("Customer profile")
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                               "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly charges", 0.0, 300.0, 70.0)
    total = st.number_input("Total charges", 0.0, 20000.0, float(tenure * monthly))
    predict = st.button("Predict churn", type="primary")
sample = pd.DataFrame([{
    "gender": gender, "SeniorCitizen": senior, "Partner": partner,
    "Dependents": dependents, "tenure": tenure, "PhoneService": "Yes",
    "MultipleLines": "No", "InternetService": internet,
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": contract, "PaperlessBilling": "Yes", "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": total
}])
if predict:
    probability = float(model.predict_proba(sample)[0, 1])
    st.subheader("Prediction")
    st.metric("Estimated churn probability", f"{probability:.1%}")
    st.write("**Likely to churn**" if probability >= 0.5 else "**Not likely to churn**")
    st.progress(probability)
    st.info("This estimate is based on patterns in the training dataset; it should not be used alone for consequential customer decisions.")
st.subheader("Model evaluation")
if METRICS_PATH.exists():
    data = json.loads(METRICS_PATH.read_text())
    st.write("Selected model:", data.get("selected_model"))
    st.json(data.get("final_test_metrics", {}))
    image_path = REPORT_DIR / "shap_bar.png"
    if image_path.exists():
        st.image(str(image_path), caption="Global SHAP feature importance")
else:
    st.warning("Evaluation metrics will appear after training.")
