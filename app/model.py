import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_PATH = Path("ml/churn_model.pkl")
_model = None

def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Model not found. Run: python ml/train.py"
            )
        _model = joblib.load(MODEL_PATH)
    return _model

def predict_churn(data: dict) -> dict:
    model = load_model()

    feature_order = [
        "gender", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod",
        "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"
    ]

    df = pd.DataFrame([data])[feature_order]

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    # Risk level
    if probability < 0.3:
        risk_level = "Low"
        message = "This customer is unlikely to churn. Keep up the good service!"
    elif probability < 0.6:
        risk_level = "Medium"
        message = "Moderate churn risk. Consider proactive engagement."
    else:
        risk_level = "High"
        message = "High churn risk! Immediate retention action recommended."

    return {
        "churn_prediction": bool(prediction),
        "churn_probability": round(float(probability), 4),
        "risk_level": risk_level,
        "message": message
    }