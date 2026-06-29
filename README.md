# Customer Churn Prediction
Live link:https://telcom-customer-churn-prediction.vercel.app/
Telco churn predictor using Random Forest + FastAPI + custom HTML/CSS UI.

## Dataset
Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Download CSV → place in `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Setup

1. Install dependencies
   pip install -r requirements.txt

2. Train the model
   python ml/train.py

3. Run the server
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

4. Open browser
   http://localhost:8000
