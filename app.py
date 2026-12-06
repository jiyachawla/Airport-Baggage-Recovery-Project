
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import pandas as pd
import os

app = FastAPI(title="Airport Baggage Recovery API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("best_model.joblib")

# Serve CSS and JavaScript files
app.mount("/static", StaticFiles(directory=".", check_dir=False), name="static")


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/predict")
def predict(data: dict):

    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)[0]

    result = "Recovered within 48 hours" if prediction == 1 else "Not recovered within 48 hours"

    return {
        "prediction": int(prediction),
        "result": result
    }