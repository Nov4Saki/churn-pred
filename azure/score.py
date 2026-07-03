import os
import json
import joblib
import pandas as pd
import numpy as np
from inference_schema.parameter_types.numpy_parameter_type import NumpyParameterType
from inference_schema.parameter_types.pandas_parameter_type import PandasParameterType
from inference_schema.schema_decorators import input_schema, output_schema

# Global variables for caching model and assets
model = None
feature_cols = None
medians = None

def init():
    """
    Called when the service is loaded. It loads the serialized model and configuration assets.
    """
    global model, feature_cols, medians
    model_dir = os.getenv('AZUREML_MODEL_DIR')
    if model_dir is None:
        model_dir = os.path.join(os.path.dirname(__file__), '..', 'churn-pred-server', 'models')
        
    model_path = os.path.join(model_dir, 'churn_model.joblib')
    feature_cols_path = os.path.join(model_dir, 'feature_columns.json')
    medians_path = os.path.join(model_dir, 'medians.json')
    
    model = joblib.load(model_path)
    
    with open(feature_cols_path, 'r') as f:
        feature_cols = json.load(f)
        
    with open(medians_path, 'r') as f:
        medians = json.load(f)
        
    print("Azure ML Scoring Service Initialized successfully.")

# Define schemas for automated swagger UI docs inside Azure ML
input_sample = pd.DataFrame(data=[{
    "mobile_number": 9999990001,
    "arpu_8": 200.0,
    "arpu_7": 150.0,
    "arpu_6": 180.0,
    "total_og_mou_8": 30.0,
    "total_og_mou_7": 45.0,
    "total_og_mou_6": 40.0,
    "total_ic_mou_8": 15.0,
    "total_ic_mou_7": 20.0,
    "total_ic_mou_6": 25.0,
    "total_rech_amt_8": 220,
    "total_rech_amt_7": 180,
    "total_rech_amt_6": 200,
    "total_rech_num_8": 4,
    "total_rech_num_7": 3,
    "total_rech_num_6": 5,
    "aon": 500,
    "vol_2g_mb_8": 0.0,
    "vol_2g_mb_7": 0.0,
    "vol_2g_mb_6": 0.0,
    "vol_3g_mb_8": 0.0,
    "vol_3g_mb_7": 0.0,
    "vol_3g_mb_6": 0.0
}])

output_sample = np.array([{"prediction": 0, "probability": 0.1542, "risk_level": "Low"}])

@input_schema('data', PandasParameterType(input_sample))
@output_schema(NumpyParameterType(output_sample))
def run(data):
    """
    Main execution method called on endpoint request invocation.
    Processes the raw features, aligns columns, and returns model predictions.
    """
    global model, feature_cols, medians
    try:
        # Preprocessing details
        zero_cols = [c for c in data.columns if any(x in c for x in ['_mou_', 'vol_', 'rech_data', 'rech_amt_data', 'count_rech_'])]
        data[zero_cols] = data[zero_cols].fillna(0)
        
        for col in data.columns:
            if col in medians and pd.isnull(data[col]).any():
                data[col] = data[col].fillna(medians[col])
                
        features_to_average = ['arpu', 'total_og_mou', 'total_ic_mou', 'total_rech_amt', 'total_rech_num']
        for feat in features_to_average:
            if f'{feat}_6' in data.columns and f'{feat}_7' in data.columns and f'{feat}_8' in data.columns:
                data[f'avg_{feat}_6_7'] = (data[f'{feat}_6'] + data[f'{feat}_7']) / 2
                data[f'{feat}_drop_8'] = data[f'{feat}_8'] - data[f'avg_{feat}_6_7']
                data[f'{feat}_ratio_8'] = data[f'{feat}_8'] / (data[f'avg_{feat}_6_7'] + 0.001)
                
        if 'vol_2g_mb_8' in data.columns and 'vol_3g_mb_8' in data.columns:
            data['data_dropped_to_zero_8'] = np.where(
                (data['vol_2g_mb_6'] + data['vol_2g_mb_7'] > 0) & (data['vol_2g_mb_8'] == 0), 1, 0
            )
            
        X = pd.DataFrame(0.0, index=data.index, columns=feature_cols)
        for col in feature_cols:
            if col in data.columns:
                X[col] = data[col].astype(float)
                
        probs = model.predict_proba(X)[:, 1]
        
        threshold = 0.5
        results = []
        for prob in probs:
            if prob >= 0.7:
                risk = "High"
            elif prob >= 0.3:
                risk = "Medium"
            else:
                risk = "Low"
                
            pred_label = 1 if prob >= threshold else 0
            
            results.append({
                "prediction": int(pred_label),
                "probability": float(round(prob, 4)),
                "risk_level": risk
            })
            
        return results
    except Exception as e:
        error = str(e)
        return {"error": error}
