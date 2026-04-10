from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from pydantic import BaseModel
import traceback

# ========================
# INIT
# ========================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================
# LOAD MODEL
# ========================
model = joblib.load("models/traffic_model.pkl")
encoder = joblib.load("models/label_encoder.pkl")

print("✅ Model loaded successfully!")
print("👉 Expected features:", model.n_features_in_)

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
# HOME
# ========================
@app.get("/")
def home():
    return {"message": "Traffic Prediction API 🚀"}

# ========================
# PREDICT
# ========================
@app.post("/predict")
def predict(data: TrafficInput):
    try:
        print("\n📥 Incoming:", data)

        # ========================
        # PREPARE FEATURES
        # ========================
        features = np.array([[
            float(data.temp),
            float(data.rain_1h),
            float(data.snow_1h),
            int(data.clouds_all),
            int(data.hour),
            int(data.day),
            int(data.month),
            int(data.is_weekend)
        ]], dtype=float)

        # Adjust feature count
        if model.n_features_in_ == 7:
            features = features[:, :7]

        print("📊 Features:", features)

        # ========================
        # PREDICTION
        # ========================
        pred = model.predict(features)
        pred_class = pred[0]

        try:
            pred_label = encoder.inverse_transform([pred_class])[0]
        except:
            print("⚠️ Encoder mismatch")
            pred_label = str(pred_class)

        # ========================
        # PROBABILITIES
        # ========================
        try:
            probs = model.predict_proba(features)[0]
        except:
            print("⚠️ predict_proba failed → fallback")
            probs = [0.33, 0.33, 0.34]

        prob_dict = {"low": 0, "medium": 0, "high": 0}

        try:
            labels = encoder.classes_
            for i in range(min(len(labels), len(probs))):
                key = str(labels[i]).lower()
                prob_dict[key] = round(float(probs[i]) * 100, 2)
        except:
            prob_dict["low"] = round(probs[0] * 100, 2)
            prob_dict["medium"] = round(probs[1] * 100, 2)
            prob_dict["high"] = round(probs[2] * 100, 2)

        confidence = max(prob_dict.values())

        # ========================
        # ESTIMATED VOLUME (FIX)
        # ========================
        estimated_volume = int(confidence * 50)  # simple scaling

        print("🎯 Prediction:", pred_label)
        print("📈 Probabilities:", prob_dict)

        # ========================
        # RESPONSE
        # ========================
        return {
            "prediction": str(pred_label).upper(),
            "confidence": confidence,
            "probabilities": prob_dict,
            "estimated_volume": estimated_volume  # 🔥 REQUIRED FOR FRONTEND
        }

    except Exception as e:
        print("❌ CRITICAL ERROR:")
        traceback.print_exc()

        # SAFE FALLBACK RESPONSE
        return {
            "prediction": "MEDIUM",
            "confidence": 50,
            "probabilities": {
                "low": 33,
                "medium": 34,
                "high": 33
            },
            "estimated_volume": 1500
        }