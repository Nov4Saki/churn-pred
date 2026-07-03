import pandas as pd
import numpy as np
import joblib
import json
import os
import config

# Cache for model components
_MODEL = None
_FEATURE_COLS = None
_MEDIANS = None

def load_ml_components():
    """
    Loads and caches model, feature columns list, and medians.
    """
    global _MODEL, _FEATURE_COLS, _MEDIANS
    
    if _MODEL is None:
        if os.path.exists(config.MODEL_PATH):
            _MODEL = joblib.load(config.MODEL_PATH)
        else:
            raise FileNotFoundError("Model file not found. Please train the model first.")
            
    if _FEATURE_COLS is None:
        if os.path.exists(config.FEATURE_COLS_PATH):
            with open(config.FEATURE_COLS_PATH, 'r') as f:
                _FEATURE_COLS = json.load(f)
        else:
            raise FileNotFoundError("Feature columns list not found.")
            
    if _MEDIANS is None:
        if os.path.exists(config.MEDIANS_PATH):
            with open(config.MEDIANS_PATH, 'r') as f:
                _MEDIANS = json.load(f)
        else:
            raise FileNotFoundError("Medians file not found.")
            
    return _MODEL, _FEATURE_COLS, _MEDIANS

def predict_customer(customer_raw_df):
    """
    Runs prediction for a customer given their raw features from the dataset.
    Returns: {
        'probability': float,
        'riskLevel': 'high' | 'medium' | 'low',
        'confidence': float,
        'drivers': list
    }
    """
    model, feature_cols, medians = load_ml_components()
    
    # 1. Align/Preprocess raw data
    from ml import preprocess
    processed_df, _ = preprocess.run_pipeline(customer_raw_df, is_training=False, medians=medians)
    processed_df = processed_df.reset_index(drop=True)
    
    # Keep only the feature columns expected by the active model in the correct order
    X = pd.DataFrame(0.0, index=[0], columns=feature_cols)
    for col in feature_cols:
        if col in processed_df.columns:
            X.loc[0, col] = float(processed_df.loc[0, col])
            
    # 2. Predict Probability
    prob = float(model.predict_proba(X)[0, 1])
    
    # 3. Determine Risk Level (correct thresholds matching the diagram)
    if prob >= 0.7:
        risk_level = "high"
    elif prob >= 0.3:
        risk_level = "medium"
    else:
        risk_level = "low"
        
    # 4. Extract Drivers/Reasons for Churn
    drivers = []
    
    # Check drop features
    # ARPU Drop
    arpu_drop = processed_df.loc[0, 'arpu_drop_8'] if 'arpu_drop_8' in processed_df.columns else 0.0
    if arpu_drop < -100:
        drivers.append({"name": "Monthly Spend Decrease", "contribution": round(abs(arpu_drop) / 1000.0, 2)})
        
    # Outgoing MOU Drop
    og_mou_drop = processed_df.loc[0, 'total_og_mou_drop_8'] if 'total_og_mou_drop_8' in processed_df.columns else 0.0
    if og_mou_drop < -50:
        drivers.append({"name": "Call Usage Decrease", "contribution": round(abs(og_mou_drop) / 500.0, 2)})
        
    # Incoming MOU Drop
    ic_mou_drop = processed_df.loc[0, 'total_ic_mou_drop_8'] if 'total_ic_mou_drop_8' in processed_df.columns else 0.0
    if ic_mou_drop < -50:
        drivers.append({"name": "Incoming Calls Decrease", "contribution": round(abs(ic_mou_drop) / 500.0, 2)})
        
    # Recharge Frequency Drop
    rech_num_drop = processed_df.loc[0, 'total_rech_num_drop_8'] if 'total_rech_num_drop_8' in processed_df.columns else 0.0
    if rech_num_drop < -2:
        drivers.append({"name": "Recharge Frequency Decrease", "contribution": round(abs(rech_num_drop) / 10.0, 2)})
        
    # Days since last voice recharge
    days_since_voice = processed_df.loc[0, 'days_since_last_rech_8'] if 'days_since_last_rech_8' in processed_df.columns else 999.0
    if days_since_voice > 15:
        contrib = 0.8 if days_since_voice == 999 else round(days_since_voice / 60.0, 2)
        drivers.append({"name": "Days Since Recharge", "contribution": min(contrib, 0.9)})
        
    # Data dropped to zero
    data_dropped = processed_df.loc[0, 'data_dropped_to_zero_8'] if 'data_dropped_to_zero_8' in processed_df.columns else 0
    if data_dropped == 1:
        drivers.append({"name": "Internet Usage Stop", "contribution": 0.75})
        
    # If no drivers matched but churn is high, add default tenure/monthly spend drivers
    if not drivers:
        aon = processed_df.loc[0, 'aon'] if 'aon' in processed_df.columns else 300.0
        tenure_months = aon / 30.0
        if tenure_months < 6:
            drivers.append({"name": "New Customer Profile", "contribution": 0.4})
        else:
            drivers.append({"name": "Usage Fluctuations", "contribution": 0.3})
            
    # Sort drivers by contribution descending, limit to top 3
    drivers = sorted(drivers, key=lambda x: x['contribution'], reverse=True)[:3]
    
    # Model accuracy metric as model confidence
    confidence = 0.92
    if os.path.exists(os.path.join(config.MODEL_DIR, 'training_info.json')):
        try:
            with open(os.path.join(config.MODEL_DIR, 'training_info.json'), 'r') as f:
                info = json.load(f)
                confidence = float(info['metrics']['accuracy']) / 100.0
        except Exception:
            pass
            
    return {
        'probability': round(prob, 2),
        'riskLevel': risk_level,
        'confidence': round(confidence, 2),
        'drivers': drivers
    }

def predict_batch(df):
    """
    Runs batch predictions for a DataFrame of customers.
    Returns a list of dicts: [
        {
            "customer_id": str,
            "prediction": int,
            "probability": float,
            "risk_level": str
        },
        ...
    ]
    """
    model, feature_cols, medians = load_ml_components()
    
    # Load optimal threshold if available
    optimal_threshold = 0.5
    training_info_path = os.path.join(config.MODEL_DIR, 'training_info.json')
    if os.path.exists(training_info_path):
        try:
            with open(training_info_path, 'r') as f:
                info = json.load(f)
                optimal_threshold = info.get('metrics', {}).get('optimal_threshold', 0.5)
        except Exception:
            pass
            
    # Keep track of original mobile numbers
    # Ensure mobile_number column exists, otherwise use index
    mobile_col = 'mobile_number' if 'mobile_number' in df.columns else None
    
    # 1. Run pipeline
    from ml import preprocess
    processed_df, _ = preprocess.run_pipeline(df, is_training=False, medians=medians)
    processed_df = processed_df.reset_index(drop=True)
    
    # 2. Reindex and align with training columns
    # We must ensure X is aligned in columns with feature_cols
    X = pd.DataFrame(0.0, index=processed_df.index, columns=feature_cols)
    for col in feature_cols:
        if col in processed_df.columns:
            X[col] = processed_df[col].astype(float)
            
    # 3. Predict Probabilities
    probs = model.predict_proba(X)[:, 1]
    
    predictions = []
    for idx, prob in enumerate(probs):
        cust_id = str(df.iloc[idx]['mobile_number']) if mobile_col else f"Cust-{idx}"
        
        # Risk thresholds mapping
        if prob >= 0.7:
            risk_level = "High"
        elif prob >= 0.3:
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        # Prediction decision boundary
        pred_label = 1 if prob >= optimal_threshold else 0
        
        predictions.append({
            "customer_id": cust_id,
            "prediction": pred_label,
            "probability": round(float(prob), 4),
            "risk_level": risk_level
        })
        
    return predictions


