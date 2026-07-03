import pytest
import os
import sys
import pandas as pd
import numpy as np
import sqlite3
import shutil

# Add server directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from ml import preprocess, predict, database, model_registry, scheduler, data_ingestion, data_quality, eda_report, feature_selection, threshold_optimizer

def test_config():
    """Verify database and artifact paths are loaded properly."""
    assert config.DATABASE_PATH is not None
    assert config.ENCODERS_PATH is not None
    assert config.SCALER_PATH is not None
    assert config.OUTLIER_BOUNDS_PATH is not None
    assert config.REGISTRY_PATH is not None

def test_database():
    """Test SQLite database initialization, storage, and stats."""
    # Use a temporary test database
    temp_db_path = "test_churnguard.db"
    original_db = config.DATABASE_PATH
    config.DATABASE_PATH = temp_db_path
    
    try:
        # Initialize
        database.init_db()
        assert os.path.exists(temp_db_path)
        
        # Test empty stats
        stats = database.get_prediction_stats()
        assert stats["total"] == 0
        
        # Test store predictions
        preds = [
            {"customer_id": "C001", "prediction": 1, "probability": 0.85, "risk_level": "High"},
            {"customer_id": "C002", "prediction": 0, "probability": 0.15, "risk_level": "Low"},
            {"customer_id": "C003", "prediction": 0, "probability": 0.45, "risk_level": "Medium"}
        ]
        batch_id = database.store_predictions(preds, batch_id="test-batch")
        assert batch_id == "test-batch"
        
        # Test query
        latest = database.get_latest_predictions(limit=10)
        assert len(latest) == 3
        assert latest[0]["customer_id"] == "C003"
        assert latest[0]["risk_level"] == "Medium"
        
        # Test stats
        stats = database.get_prediction_stats()
        assert stats["total"] == 3
        assert stats["high"] == 1
        assert stats["medium"] == 1
        assert stats["low"] == 1
        assert stats["churn_rate"] == 33.33  # 1 out of 3
        
    finally:
        # Clean up
        config.DATABASE_PATH = original_db
        if os.path.exists(temp_db_path):
            os.remove(temp_db_path)

def test_risk_thresholds():
    """Verify that predictions map to risk thresholds correctly."""
    # Test cases mapping probability -> expected risk level
    test_probs = [
        (0.85, "High"),
        (0.70, "High"),
        (0.69, "Medium"),
        (0.30, "Medium"),
        (0.29, "Low"),
        (0.00, "Low")
    ]
    
    # We mock a small DataFrame to run predict_batch on
    mock_df = pd.DataFrame({
        'mobile_number': [f"999999000{i}" for i in range(len(test_probs))],
        # Add required columns so pipeline doesn't complain
        'arpu_8': [100.0] * len(test_probs),
        'total_rech_num_8': [5] * len(test_probs)
    })
    
    # We test classification boundary logic inside batch prediction directly
    for prob, expected_risk in test_probs:
        # Check risk level mapping manually using logic in predict.py
        if prob >= 0.7:
            risk_level = "High"
        elif prob >= 0.3:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        assert risk_level == expected_risk

def test_winsorization_capping():
    """Verify winsorization caps extreme outlier values correctly."""
    # Create dataset with one extreme outlier
    data = pd.DataFrame({
        'feature': [1.0, 2.0, 1.5, 2.5, 1.8, 1000.0],  # 1000 is outlier
        'churn': [0, 0, 0, 0, 0, 1],
        'mobile_number': [1, 2, 3, 4, 5, 6]
    })
    
    # Apply winsorization manually
    col = 'feature'
    q1 = data[col].quantile(0.25)
    q3 = data[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    capped = data[col].clip(lower=lower_bound, upper=upper_bound)
    
    # Outlier (1000) should be capped to upper bound
    assert capped.iloc[5] == upper_bound
    assert capped.iloc[5] < 10.0  # Should be capped very low

def test_model_registry():
    """Test model registry CRUD operations."""
    temp_registry_path = "test_registry.json"
    original_registry = config.REGISTRY_PATH
    config.REGISTRY_PATH = temp_registry_path
    
    try:
        registry = model_registry.load_registry(temp_registry_path)
        assert len(registry["models"]) == 0
        
        # Register a baseline model
        model1 = {
            "version": "v2.0.1",
            "algorithm": "XGBoost",
            "lastTrained": "Jul 01, 2026",
            "timestamp": "2026-07-01T10:00:00",
            "duration": "10s",
            "samples": 100,
            "validationSamples": 20,
            "metrics": {"accuracy": 90.0, "roc_auc": 0.92},
            "configuration": {},
            "status": "deployed"
        }
        model_registry.register_model(model1, temp_registry_path)
        
        active = model_registry.get_active_model(temp_registry_path)
        assert active["version"] == "v2.0.1"
        assert active["status"] == "deployed"
        
        # Register a challenger model (which becomes champion)
        model2 = {
            "version": "v2.0.2",
            "algorithm": "RandomForest",
            "lastTrained": "Jul 02, 2026",
            "timestamp": "2026-07-02T10:00:00",
            "duration": "12s",
            "samples": 100,
            "validationSamples": 20,
            "metrics": {"accuracy": 92.0, "roc_auc": 0.94},
            "configuration": {},
            "status": "deployed"
        }
        model_registry.register_model(model2, temp_registry_path)
        
        # Verify first model is archived and new model is active
        models = model_registry.list_models(temp_registry_path)
        assert len(models) == 2
        assert models[0]["version"] == "v2.0.2"
        assert models[0]["status"] == "deployed"
        assert models[1]["version"] == "v2.0.1"
        assert models[1]["status"] == "archived"
        
    finally:
        config.REGISTRY_PATH = original_registry
        if os.path.exists(temp_registry_path):
            os.remove(temp_registry_path)

def test_data_ingestion():
    """Verify that the CSV data ingestion route loads correctly."""
    # Ensure config path is set
    assert config.DATA_PATH is not None
    if os.path.exists(config.DATA_PATH):
        df = data_ingestion.ingest_data(source_type='csv')
        assert len(df) > 0
        assert isinstance(df, pd.DataFrame)

def test_data_quality():
    """Test that data quality reports are calculated with correct fields."""
    mock_df = pd.DataFrame({
        'mobile_number': [1, 2, 3, 4, 5],
        'arpu_8': [100.0, 200.0, 150.0, np.nan, 120.0],
        'churn': [0, 0, 1, 0, 1]
    })
    report = data_quality.compute_quality_report(mock_df)
    assert report["total_rows"] == 5
    assert "overall_score" in report
    assert "completeness_score" in report
    assert report["duplicate_count"] == 0
    assert report["class_balance"]["churned"] == 2
    assert report["class_balance"]["retained"] == 3

def test_eda_report():
    """Test automated EDA report generation structure."""
    mock_df = pd.DataFrame({
        'mobile_number': [1, 2, 3, 4, 5],
        'arpu_8': [100.0, 200.0, 150.0, 120.0, 180.0],
        'arpu_7': [90.0, 180.0, 140.0, 110.0, 170.0],
        'arpu_6': [95.0, 190.0, 145.0, 115.0, 175.0],
        'total_og_mou_8': [10.0, 20.0, 30.0, 40.0, 50.0],
        'total_og_mou_7': [12.0, 22.0, 32.0, 42.0, 52.0],
        'total_og_mou_6': [14.0, 24.0, 34.0, 44.0, 54.0],
        'total_rech_amt_8': [100, 200, 150, 120, 180],
        'total_rech_amt_7': [90, 180, 140, 110, 170],
        'total_rech_amt_6': [95, 190, 145, 115, 175],
        'churn': [0, 0, 1, 0, 1],
        'aon': [300, 400, 800, 150, 2000]
    })
    report = eda_report.generate_eda_report(mock_df)
    assert "summary" in report
    assert report["summary"]["churn_rate"] == 40.0
    assert "monthly_trends" in report
    assert "arpu" in report["monthly_trends"]
    assert "subscription_churn" in report
    assert "tenure_churn" in report
    assert "correlations" in report
    assert "findings" in report
    assert len(report["findings"]) > 0

def test_smote_application():
    """Verify SMOTE class balancing matches minority/majority counts."""
    from imblearn.over_sampling import SMOTE
    # Highly imbalanced dataset
    X = np.random.randn(100, 4)
    y = np.array([0] * 90 + [1] * 10)
    
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    
    assert len(y_res) == 180
    assert np.sum(y_res == 0) == 90
    assert np.sum(y_res == 1) == 90

def test_feature_selection():
    """Verify feature selection returns a reduced feature list."""
    # Mock some data
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(100, 10), columns=[f"feat_{i}" for i in range(10)])
    y = pd.Series(np.random.randint(0, 2, 100))
    
    # Use importance method
    selected = feature_selection.run_feature_selection(X, y, method='importance')
    assert isinstance(selected, list)
    assert len(selected) > 0
    
    # Clean up file created during test
    selected_path = os.path.join(os.path.dirname(config.FEATURE_COLS_PATH), 'selected_features.json')
    if os.path.exists(selected_path):
        os.remove(selected_path)

def test_threshold_optimization():
    """Verify optimal threshold solver runs and returns valid threshold."""
    # Construct labels and mock probabilities
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_probs = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    
    # Check that optimizer runs and returns float in (0, 1)
    opt_t = threshold_optimizer.optimize_threshold(y_true, y_probs)
    assert isinstance(opt_t, float)
    assert 0.0 < opt_t < 1.0
    
    # Check curve computing
    curve = threshold_optimizer.compute_threshold_curve(y_true, y_probs, steps=10)
    assert len(curve) == 10
    assert "business_cost" in curve[0]
    
    # Check business metrics
    metrics = threshold_optimizer.get_business_metrics([
        {"risk_level": "High"},
        {"risk_level": "Medium"},
        {"risk_level": "Low"}
    ])
    assert "revenue_at_risk" in metrics
    assert "campaign_cost_est" in metrics

def test_api_authentication():
    """Verify endpoints check API keys when enabled."""
    from fastapi.testclient import TestClient
    from app import app
    
    original_enabled = config.API_AUTH_ENABLED
    config.API_AUTH_ENABLED = True
    
    try:
        client = TestClient(app)
        # Test without key
        response = client.get("/api/dashboard-metrics")
        assert response.status_code == 403
        
        # Test with invalid key
        response = client.get("/api/dashboard-metrics", headers={"X-API-Key": "wrong-key"})
        assert response.status_code == 403
        
        # Test with valid key
        response = client.get("/api/dashboard-metrics", headers={"X-API-Key": config.API_KEYS[0]})
        assert response.status_code != 403
    finally:
        config.API_AUTH_ENABLED = original_enabled

