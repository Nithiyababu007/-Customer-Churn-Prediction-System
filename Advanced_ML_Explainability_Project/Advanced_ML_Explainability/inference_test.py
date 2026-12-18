import joblib
import pandas as pd
from src.config import MODEL_PATH

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact missing. Run `python -m src.train` first.")
    model = joblib.load(MODEL_PATH)
    # Generic plausible example matching IBM Telco columns.
    sample = pd.DataFrame([{
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
        "Dependents": "No", "tenure": 5, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0,
        "TotalCharges": 425.0
    }])
    probability = float(model.predict_proba(sample)[0, 1])
    prediction = int(probability >= 0.5)
    print("Prediction:", "Likely to churn" if prediction else "Not likely to churn")
    print(f"Churn probability: {probability:.3f}")

if __name__ == "__main__":
    main()
