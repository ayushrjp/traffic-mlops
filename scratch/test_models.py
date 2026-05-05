import joblib
import onnxruntime as ort
import numpy as np

print("Loading models...")
try:
    model = joblib.load("models/traffic_model.pkl")
    print("Standard model loaded.")
    encoder = joblib.load("models/label_encoder.pkl")
    print("Encoder loaded.")
    onnx_session = ort.InferenceSession("models/traffic_model.onnx")
    print("ONNX model loaded.")
    print("All models loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")
