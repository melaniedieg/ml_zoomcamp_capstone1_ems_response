import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="NYC EMS Response Time Predictor")

bundle = joblib.load("models/ems_hourly_model.joblib")

model = bundle["model"]
features = bundle["features"]
categorical_features = bundle["categorical_features"]
baseline_feature = bundle["baseline_feature"]

@app.get("/health")
def health():
    return {"status": "ok"}

def predict_response(input_data):
    X = pd.DataFrame([input_data], columns=features)
    X[categorical_features] = X[categorical_features].astype(str)

    residual = model.predict(X)[0]
    baseline = X[baseline_feature].iloc[0]

    return float(baseline + residual)
    
class PredictionInput(BaseModel):
    borough: str
    hour: str
    day_of_week: str
    month: str

    city_demand_15m: float
    city_demand_30m: float
    city_demand_60m: float
    city_high_priority_demand_60m: float
    city_awaiting_assignment_60m: float
    city_assigned_awaiting_scene_60m: float
    city_recent_response_60m: float
    city_recent_response_24h: float
    city_recent_response_n_60m: float

    borough_demand_15m: float
    borough_demand_30m: float
    borough_demand_60m: float
    borough_high_priority_demand_60m: float
    borough_awaiting_assignment_60m: float
    borough_assigned_awaiting_scene_60m: float
    borough_recent_response_60m: float
    borough_recent_response_24h: float
    borough_recent_response_n_60m: float

    city_awaiting_assignment_6h: float
    city_awaiting_scene_6h: float
    city_on_scene_6h: float
    city_transport_6h: float
    city_hospital_to_close_6h: float

    borough_awaiting_assignment_6h: float
    borough_awaiting_scene_6h: float
    borough_on_scene_6h: float
    borough_transport_6h: float
    borough_hospital_to_close_6h: float

@app.post("/predict")
def predict(input_data: PredictionInput):
    seconds = predict_response(input_data.model_dump())

    return {
        "predicted_response_seconds": seconds,
        "predicted_response_minutes": seconds / 60
    }
