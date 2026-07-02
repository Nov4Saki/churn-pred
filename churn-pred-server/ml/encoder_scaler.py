import joblib
import json
import os
import config

def save_encoders(encoders, path=config.ENCODERS_PATH):
    """
    Saves a dictionary of fitted LabelEncoder objects.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(encoders, path)

def load_encoders(path=config.ENCODERS_PATH):
    """
    Loads and returns a dictionary of fitted LabelEncoder objects.
    """
    if os.path.exists(path):
        return joblib.load(path)
    return {}

def save_scaler(scaler, path=config.SCALER_PATH):
    """
    Saves a fitted StandardScaler object.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)

def load_scaler(path=config.SCALER_PATH):
    """
    Loads and returns a fitted StandardScaler object.
    """
    if os.path.exists(path):
        return joblib.load(path)
    return None

def save_outlier_bounds(bounds, path=config.OUTLIER_BOUNDS_PATH):
    """
    Saves outlier bounds dictionary.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(bounds, f, indent=2)

def load_outlier_bounds(path=config.OUTLIER_BOUNDS_PATH):
    """
    Loads outlier bounds dictionary.
    """
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}
