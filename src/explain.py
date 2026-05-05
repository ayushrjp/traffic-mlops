import shap
import joblib
import pandas as pd
import numpy as np

# ========================
# LOAD MODEL
# ========================
model = joblib.load("models/traffic_model.pkl")
print("✅ Model loaded")

# ========================
# CREATE EXPLAINER
# ========================
explainer = shap.Explainer(model)

# ========================
# SAMPLE INPUT
# ========================
sample = pd.DataFrame([[25, 0, 0, 40, 18, 10, 5, 0]], columns=[
    'temp',
    'rain_1h',
    'snow_1h',
    'clouds_all',
    'hour',
    'day',
    'month',
    'is_weekend'
])

# ========================
# PREDICTION
# ========================
pred_class = model.predict(sample)[0]
print("🎯 Predicted Class:", pred_class)

# ========================
# SHAP VALUES
# ========================
shap_values = explainer(sample)

# Convert safely
shap_array = np.array(shap_values.values)

print("🔍 SHAP shape:", shap_array.shape)

# ========================
# HANDLE MULTI-CLASS SAFELY
# ========================
if shap_array.ndim == 3:
    # Case 1: (1, classes, features)
    if shap_array.shape[1] == 3:
        shap_array = shap_array[0][pred_class]

    # Case 2: (1, features, classes)
    elif shap_array.shape[2] == 3:
        shap_array = shap_array[0][:, pred_class]

    else:
        raise ValueError("Unexpected SHAP shape")

elif shap_array.ndim == 2:
    shap_array = shap_array[0]

else:
    raise ValueError("Unsupported SHAP output format")

# ========================
# CREATE EXPLANATION
# ========================
feature_names = sample.columns
shap_dict = {}

for i in range(len(feature_names)):
    shap_dict[feature_names[i]] = round(float(shap_array[i]), 3)

# ========================
# OUTPUT
# ========================
print("\n📊 SHAP Feature Contribution:")
for k, v in shap_dict.items():
    print(f"{k}: {v}")