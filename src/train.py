import pandas as pd
import joblib
import numpy as np
import os
import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight

from xgboost import XGBClassifier

# 🔥 MLFLOW
import mlflow
import mlflow.sklearn

# ========================
# SETUP
# ========================
os.makedirs("models", exist_ok=True)

mlflow.set_experiment("traffic_prediction")

# ========================
# LOAD DATA
# ========================
df = pd.read_csv("data/traffic.csv")

print("✅ Dataset loaded!")
print("Total rows:", len(df))

# ========================
# HANDLE MISSING VALUES
# ========================
df['rain_1h'] = df['rain_1h'].fillna(0)
df['snow_1h'] = df['snow_1h'].fillna(0)
df['clouds_all'] = df['clouds_all'].fillna(df['clouds_all'].median())

df['weather_main'] = df['weather_main'].fillna("Unknown")
df['weather_description'] = df['weather_description'].fillna("Unknown")
df['holiday'] = df['holiday'].fillna("None")

print("✅ Missing values handled")

# ========================
# FEATURE ENGINEERING
# ========================
df['date_time'] = pd.to_datetime(df['date_time'])

df['hour'] = df['date_time'].dt.hour
df['day'] = df['date_time'].dt.day
df['month'] = df['date_time'].dt.month

df['is_weekend'] = (df['date_time'].dt.weekday >= 5).astype(int)

print("✅ Time features created")

# ========================
# TARGET CREATION
# ========================
def categorize(volume):
    if volume < 2000:
        return "Low"
    elif volume < 5000:
        return "Medium"
    else:
        return "High"

df['traffic_level'] = df['traffic_volume'].apply(categorize)

print("✅ Target variable created")

# ========================
# CLASS DISTRIBUTION
# ========================
print("\nClass Distribution:")
print(df['traffic_level'].value_counts())

# ========================
# SELECT FEATURES
# ========================
features = [
    'temp',
    'rain_1h',
    'snow_1h',
    'clouds_all',
    'hour',
    'day',
    'month',
    'is_weekend'
]

X = df[features]

# ========================
# ENCODE TARGET
# ========================
le = LabelEncoder()
y = le.fit_transform(df['traffic_level'])

joblib.dump(le, "models/label_encoder.pkl")
joblib.dump(features, "models/features.pkl")

# ========================
# HANDLE CLASS IMBALANCE
# ========================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y),
    y=y
)

weights_dict = {i: class_weights[i] for i in range(len(class_weights))}
sample_weights = np.array([weights_dict[label] for label in y])

# ========================
# TRAIN TEST SPLIT
# ========================
X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
    X, y, sample_weights,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("✅ Data split completed")

# ========================
# MODEL TRAINING (MLFLOW)
# ========================
with mlflow.start_run():

    model = XGBClassifier(
        n_estimators=500,
        max_depth=10,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.9,
        objective='multi:softmax',
        num_class=3,
        random_state=42
    )

    model.fit(X_train, y_train, sample_weight=w_train)

    print("✅ Model training completed")

    # ========================
    # EVALUATION
    # ========================
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print("\n🎯 Model Accuracy:", accuracy)

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))

    # ========================
    # LOG TO MLFLOW
    # ========================
    mlflow.log_param("n_estimators", 500)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("learning_rate", 0.03)

    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(model, "model")

# ========================
# SAVE MODEL (VERSIONING)
# ========================
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

versioned_path = f"models/traffic_model_{timestamp}.pkl"

# Save versioned model
joblib.dump(model, versioned_path)

# Save latest model (used by API)
joblib.dump(model, "models/traffic_model.pkl")

print(f"\n✅ Model saved as: {versioned_path}")
print("✅ Latest model updated: models/traffic_model.pkl")
print("📦 MLflow run completed")