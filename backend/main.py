from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import os
import sys

app = FastAPI(title="Loan Prediction API")

# Add CORS middleware to allow the frontend to communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and scaler
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ml", "models", "best_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "ml", "models", "scaler.pkl")

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    print(f"Warning: Model or scaler not found. {e}. Ensure you have run ml/train.py first.")
    model = None
    scaler = None

class LoanApplication(BaseModel):
    Gender: int  # 0: Female, 1: Male
    Married: int # 0: No, 1: Yes
    Dependents: int # 0, 1, 2, 3 (for 3+)
    Education: int # 0: Graduate, 1: Not Graduate
    Self_Employed: int # 0: No, 1: Yes
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float # 0.0 or 1.0
    Property_Area: int # 0: Rural, 1: Semiurban, 2: Urban

@app.get("/")
def read_root():
    return {"message": "Welcome to the Loan Prediction API!"}

@app.post("/predict")
def predict_loan_status(app: LoanApplication):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Please train the model first.")
        
    input_data = pd.DataFrame([{
        "Gender": app.Gender,
        "Married": app.Married,
        "Dependents": app.Dependents,
        "Education": app.Education,
        "Self_Employed": app.Self_Employed,
        "ApplicantIncome": app.ApplicantIncome,
        "CoapplicantIncome": app.CoapplicantIncome,
        "LoanAmount": app.LoanAmount,
        "Loan_Amount_Term": app.Loan_Amount_Term,
        "Credit_History": app.Credit_History,
        "Property_Area": app.Property_Area
    }])
    
    # Ensure correct column order
    expected_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                     'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                     'Loan_Amount_Term', 'Credit_History', 'Property_Area']
    input_data = input_data[expected_cols]
    
    input_scaled = scaler.transform(input_data)
    
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1] if hasattr(model, "predict_proba") else None
    
    status = "Approved" if prediction == 1 else "Rejected"
    
    return {
        "prediction": int(prediction),
        "status": status,
        "probability": float(probability) if probability is not None else None
    }
