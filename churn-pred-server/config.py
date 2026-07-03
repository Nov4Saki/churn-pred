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
SELECTED_FEATURES_PATH = os.path.join(MODEL_DIR, 'selected_features.json')
DATABASE_PATH = os.path.join(BASE_DIR, 'churnguard.db')

# Feature Selection Settings
FEATURE_SELECTION_METHOD = 'importance' # 'importance', 'rfe', or 'mutual_info'
FEATURE_SELECTION_N = 30


# FastAPI Config
PORT = 5000
HOST = '0.0.0.0'
DEBUG = True
SECRET_KEY = 'churn-guardian-secret-key-12345'

# API Security Configurations
API_AUTH_ENABLED = False  # Set True to enable API protection via X-API-Key header
API_KEYS = ['churn-guard-secret-key-12345', 'demo-key-abc']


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

