import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

def train():
    # ── Load Dataset ──────────────────────────────────────────────
    df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    # ── Basic Cleaning ─────────────────────────────────────────────
    df.drop(columns=["customerID"], inplace=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)

    # Target
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    # ── Features ───────────────────────────────────────────────────
    categorical_cols = [
        "gender", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]
    numerical_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

    X = df[categorical_cols + numerical_cols]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ── Preprocessing Pipeline ─────────────────────────────────────
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    # ── Train ──────────────────────────────────────────────────────
    pipeline.fit(X_train, y_train)

    # ── Evaluate ───────────────────────────────────────────────────
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print(f"\n✅ Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"✅ ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # ── Save Model ─────────────────────────────────────────────────
    os.makedirs("ml", exist_ok=True)
    joblib.dump(pipeline, "ml/churn_model.pkl")
    print("\n✅ Model saved to ml/churn_model.pkl")

if __name__ == "__main__":
    train()