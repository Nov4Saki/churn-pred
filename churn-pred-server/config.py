import os

# Base Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, '..', 'data'))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_HISTORY_DIR = os.path.join(MODEL_DIR, 'history')

# Ensure models directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(MODEL_HISTORY_DIR, exist_ok=True)

# File Paths
DATA_PATH = os.path.join(DATA_DIR, 'telecom_churn_data.csv')
MODEL_PATH = os.path.join(MODEL_DIR, 'churn_model.joblib')
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, 'feature_columns.json')
MEDIANS_PATH = os.path.join(MODEL_DIR, 'medians.json')
ENCODERS_PATH = os.path.join(MODEL_DIR, 'encoders.joblib')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')
OUTLIER_BOUNDS_PATH = os.path.join(MODEL_DIR, 'outlier_bounds.json')
REGISTRY_PATH = os.path.join(MODEL_DIR, 'registry.json')
DATABASE_PATH = os.path.join(BASE_DIR, 'churnguard.db')

# FastAPI Config
PORT = 5000
HOST = '0.0.0.0'
DEBUG = True
SECRET_KEY = 'churn-guardian-secret-key-12345'

# Data Ingestion Configuration
# Supported types: 'csv', 'sql', 'blob', 'stream'
DATA_SOURCE_TYPE = 'csv' 

# SQL Connection Config
SQL_CONNECTION_STRING = 'sqlite:///churnguard.db'
SQL_QUERY = 'SELECT * FROM customers'

# Azure Blob Config
AZURE_CONTAINER = 'churn-data'
AZURE_BLOB_NAME = 'telecom_churn_data.csv'

# Simulated Streaming/Staging Config
STREAMING_STAGING_PATH = os.path.join(DATA_DIR, 'telecom_churn_staging.csv')

