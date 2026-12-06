
from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Airport Baggage Recovery API")

model = joblib.load("best_model.joblib")

@app.get("/")
def home():
    return {
        "message": "Airport Baggage Recovery API is working!"
    }

@app.post("/predict")
def predict(data: dict):

    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)[0]

    result = "Recovered within 48 hours" if prediction == 1 else "Not recovered within 48 hours"

    return {
        "prediction": int(prediction),
        "result": result
    }

