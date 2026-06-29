from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import CustomerData, PredictionResult
from app.model import predict_churn, load_model
import uvicorn

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict telecom customer churn using ML",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.on_event("startup")
async def startup_event():
    try:
        load_model()
        print("✅ Model loaded successfully")
    except FileNotFoundError as e:
        print(f"⚠️  {e}")

@app.get("/", response_class=FileResponse)
async def root():
    return FileResponse("static/index.html")

@app.post("/predict", response_model=PredictionResult)
async def predict(customer: CustomerData):
    try:
        result = predict_churn(customer.model_dump())
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": True}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)