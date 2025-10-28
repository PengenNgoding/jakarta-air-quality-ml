from fastapi import FastAPI
import joblib
from typing import List
import numpy as np

app = FastAPI()
model = None
scaler = None

@app.on_event("startup")
def _load():
    global model, scaler
    model = joblib.load("artifacts/model.pkl")
    scaler = joblib.load("artifacts/scaler.pkl")

@app.post("/predict")
def predict(x: List[float]):
    X = scaler.transform([x])
    y = model.predict(X)[0]
    return {"prediction": float(y)}
