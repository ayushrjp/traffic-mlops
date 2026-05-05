import joblib
import onnxmltools
from onnxmltools.convert.common.data_types import FloatTensorType

# Load trained model
model = joblib.load("models/traffic_model.pkl")

# 🔥 FIX: Remove feature names
model.get_booster().feature_names = None

# Define input type
initial_type = [('input', FloatTensorType([None, 8]))]

# Convert model
onnx_model = onnxmltools.convert_xgboost(model, initial_types=initial_type)

# Save ONNX model
with open("models/traffic_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("✅ ONNX model saved successfully!")