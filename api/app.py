from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from pydantic import BaseModel
import traceback
import csv
from datetime import datetime
import os

import shap
import pandas as pd
import onnxruntime as ort
from fastapi.staticfiles import StaticFiles

# ========================
# INIT
# ========================
app = FastAPI(
    title="Traffic Prediction API",
    version="2.2"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/ui", StaticFiles(directory="dashboard", html=True), name="ui")

# ========================
# LOAD MODELS
# ========================
model = joblib.load("models/traffic_model.pkl")
encoder = joblib.load("models/label_encoder.pkl")

explainer = shap.Explainer(model)
onnx_session = ort.InferenceSession("models/traffic_model.onnx")

print("Models loaded!")

# ========================
# LOGS
# ========================
os.makedirs("logs", exist_ok=True)

# ========================
# INPUT SCHEMA
# ========================
class TrafficInput(BaseModel):
    temp: float
    rain_1h: float
    snow_1h: float
    clouds_all: int
    hour: int
    day: int
    month: int
    is_weekend: int

# ========================
# LOGGING
# ========================
def log_prediction(data, prediction, confidence):
    with open("logs/predictions.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now(),
            data.temp,
            data.rain_1h,
            data.snow_1h,
            data.clouds_all,
            data.hour,
            data.day,
            data.month,
            data.is_weekend,
            prediction,
            confidence
        ])

# ========================
# DRIFT CHECK
# ========================
def check_drift(data):
    if data.temp > 50 or data.temp < -20:
        print("Drift Warning")

# ========================
# HOME
# ========================
@app.get("/")
def home():
    return {"message": "Traffic Prediction API 🚀"}

# ========================
# MAIN PREDICT
# ========================
@app.post("/predict")
def predict(data: TrafficInput):
    try:
        check_drift(data)

        features = np.array([[
            data.temp,
            data.rain_1h,
            data.snow_1h,
            data.clouds_all,
            data.hour,
            data.day,
            data.month,
            data.is_weekend
        ]])

        # Prediction
        pred_class = model.predict(features)[0]
        pred_label = encoder.inverse_transform([pred_class])[0]

        # Probabilities
        probs = model.predict_proba(features)[0]
        labels = encoder.classes_

        prob_dict = {labels[i].lower(): round(float(probs[i])*100, 2)
                     for i in range(len(labels))}

        confidence = round(float(np.max(probs))*100, 2)

        # SHAP
        sample_df = pd.DataFrame(features, columns=[
            'temp','rain_1h','snow_1h','clouds_all',
            'hour','day','month','is_weekend'
        ])

        shap_values = explainer(sample_df)
        shap_array = np.array(shap_values.values)

        if shap_array.ndim == 3:
            if shap_array.shape[1] == 3:
                shap_array = shap_array[0][pred_class]
            else:
                shap_array = shap_array[0][:, pred_class]
        else:
            shap_array = shap_array[0]

        shap_dict = {
            col: round(float(shap_array[i]), 3)
            for i, col in enumerate(sample_df.columns)
        }

        log_prediction(data, pred_label, confidence)

        # Simulate volume for UI
        volume_map = {
            "LOW": 1200,
            "MEDIUM": 3500,
            "HIGH": 6500
        }
        estimated_volume = volume_map.get(pred_label.upper(), 0)

        return {
            "prediction": pred_label.upper(),
            "confidence": confidence,
            "probabilities": prob_dict,
            "explanation": shap_dict,
            "estimated_volume": estimated_volume
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

# ========================
# ONNX PREDICTION (UPDATED)
# ========================
@app.post("/predict-onnx")
def predict_onnx(data: TrafficInput):
    try:
        features = np.array([[
            data.temp,
            data.rain_1h,
            data.snow_1h,
            data.clouds_all,
            data.hour,
            data.day,
            data.month,
            data.is_weekend
        ]], dtype=np.float32)

        input_name = onnx_session.get_inputs()[0].name
        pred = onnx_session.run(None, {input_name: features})[0]

        # Safe extraction
        if isinstance(pred, np.ndarray):
            pred_value = pred.flatten()[0]
        else:
            pred_value = pred

        # 🔥 Convert to label
        label = encoder.inverse_transform([int(pred_value)])[0]

        return {
            "onnx_prediction": label.upper()
        }

    except Exception as e:
        return {"error": str(e)}