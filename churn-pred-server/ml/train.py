import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support, confusion_matrix
import joblib
import shutil
import json
import os
from datetime import datetime
import time

import config
from ml import preprocess, data_ingestion
from ml import model_registry

def train_model(hyperparams=None, tuning_method='random', target_algorithm=None, balance_method='smote'):
    """
    Trains and evaluates Random Forest, XGBoost, and ANN (MLPClassifier).
    Selects the best baseline model, runs hyperparameter tuning (Grid or Random search),
    and performs a Champion-Challenger validation against the currently active model.
    """
    start_time = time.time()
    
    print("--- Training Pipeline Started ---")
    # 1. Load data via ingestion module
    df = data_ingestion.ingest_data()
    print(f"Original dataset shape: {df.shape}")
    
    # 2. Preprocess data (impute, winsorize, label encode, and scale)
    df_processed, medians = preprocess.run_pipeline(df, is_training=True)
    
    # Separate features, target, and groups (mobile_number)
    X = df_processed.drop(columns=['churn', 'mobile_number'], errors='ignore')
    y = df_processed['churn']
    groups = df_processed['mobile_number']
    
    feature_columns = list(X.columns)
    print(f"Dataset shape after preprocessing & feature engineering: {X.shape}")
    
    # Save the feature columns list
    with open(config.FEATURE_COLS_PATH, 'w') as f:
        json.dump(feature_columns, f)
        
    # 3. Customer-level split (GroupShuffleSplit ensures no customer data leakage)
    print("Performing customer-level train-test split...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    # Handle class imbalance for training
    print(f"Class distribution before balancing (train): {np.bincount(y_train)}")
    
    X_train_balanced, y_train_balanced = X_train, y_train
    estimated_weight = 1.0
    
    if balance_method == 'smote':
        print("Applying SMOTE to address class imbalance...")
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f"Class distribution after SMOTE (train): {np.bincount(y_train_balanced)}")
            # For tree algorithms fitted on SMOTE output, estimated_weight should be 1.0 (already balanced)
            estimated_weight = 1.0
        except Exception as e:
            print(f"Error applying SMOTE: {e}. Falling back to class weighting.")
            balance_method = 'class_weight'
            
    if balance_method == 'class_weight' or balance_method == 'none':
        num_negative = np.sum(y_train == 0)
        num_positive = np.sum(y_train == 1)
        estimated_weight = float(num_negative) / float(num_positive) if num_positive > 0 else 1.0
    
    # 4. Multi-Model Initialization & Baseline Evaluation
    print("Evaluating baseline models (XGBoost, Random Forest, ANN)...")
    
    # a) XGBoost
    xgb_base = xgb.XGBClassifier(
        n_estimators=50,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=estimated_weight,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    # b) Random Forest
    rf_base = RandomForestClassifier(
        n_estimators=50,
        max_depth=5,
        class_weight='balanced' if balance_method != 'smote' else None,
        random_state=42,
        n_jobs=-1
    )
    # c) ANN (MLPClassifier)
    ann_base = MLPClassifier(
        hidden_layer_sizes=(50,),
        max_iter=15,
        early_stopping=True,
        random_state=42
    )
    
    baselines = {
        'XGBoost': xgb_base,
        'RandomForest': rf_base,
        'ANN': ann_base
    }
    
    best_base_algo = None
    best_base_score = -1.0
    
    # Speed check: if we specify target_algorithm, we only evaluate/tune that one.
    eval_algos = [target_algorithm] if target_algorithm in baselines else baselines.keys()
    
    for algo_name in eval_algos:
        model = baselines[algo_name]
        print(f"Training baseline {algo_name}...")
        t0 = time.time()
        model.fit(X_train_balanced, y_train_balanced)
        preds_proba = model.predict_proba(X_test)[:, 1]
        score = roc_auc_score(y_test, preds_proba)
        print(f"Baseline {algo_name} ROC-AUC: {score:.4f} (took {time.time()-t0:.1f}s)")
        
        if score > best_base_score:
            best_base_score = score
            best_base_algo = algo_name
            
    print(f"Best performing baseline algorithm: {best_base_algo} with ROC-AUC = {best_base_score:.4f}")
    
    # 5. Hyperparameter Tuning on the best baseline algorithm
    best_model = None
    best_params = {}
    
    if tuning_method in ['random', 'grid']:
        print(f"Running hyperparameter tuning ({tuning_method} search) for {best_base_algo}...")
        
        # Define hyperparams grids
        grids = {
            'XGBoost': {
                'n_estimators': [50, 100],
                'max_depth': [4, 6],
                'learning_rate': [0.05, 0.1]
            },
            'RandomForest': {
                'n_estimators': [50, 100],
                'max_depth': [4, 6],
                'min_samples_split': [2, 5]
            },
            'ANN': {
                'hidden_layer_sizes': [(50,), (50, 50)],
                'alpha': [0.0001, 0.01]
            }
        }
        
        # Use simple CV with 2 splits to make search extremely fast
        # (This is a trade-off for pair programming responsiveness on large telecom dataset)
        param_grid = grids[best_base_algo]
        base_estimator = baselines[best_base_algo]
        
        if tuning_method == 'random':
            search = RandomizedSearchCV(
                base_estimator,
                param_distributions=param_grid,
                n_iter=3,
                scoring='roc_auc',
                cv=2,
                random_state=42,
                n_jobs=-1
            )
        else:
            search = GridSearchCV(
                base_estimator,
                param_grid=param_grid,
                scoring='roc_auc',
                cv=2,
                n_jobs=-1
            )
            
        search.fit(X_train_balanced, y_train_balanced)
        best_model = search.best_estimator_
        best_params = search.best_params_
        print(f"Hyperparameter tuning completed. Best params: {best_params}")
    else:
        print("Tuning skipped. Using best baseline model.")
        best_model = baselines[best_base_algo]
        # Get defaults
        if hasattr(best_model, 'get_params'):
            best_params = best_model.get_params()
            
    # Fit the best model on full training data
    print(f"Fitting final model for {best_base_algo}...")
    best_model.fit(X_train_balanced, y_train_balanced)
    
    # 6. Evaluate Challenger Model
    y_pred = best_model.predict(X_test)
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    accuracy = float(np.mean(y_test == y_pred))
    roc_auc = float(roc_auc_score(y_test, y_pred_proba))
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()
    
    duration = time.time() - start_time
    duration_str = f"{int(duration // 60)}h {int(duration % 60)}m" if duration > 3600 else f"{int(duration // 60)}m {int(duration % 60)}s"
    
    version_tag = datetime.now().strftime('%Y%m%d_%H%M%S')
    version_label = f"v2.{datetime.now().strftime('%m.%d')}.{version_tag[-6:]}"
    
    # 7. Champion-Challenger Logic
    active_model_meta = model_registry.get_active_model()
    is_better = True
    active_roc_auc = 0.0
    
    if active_model_meta is not None:
        active_roc_auc = active_model_meta.get("metrics", {}).get("roc_auc", 0.0)
        print(f"Comparing Challenger ROC-AUC ({roc_auc:.4f}) vs. Active Champion ROC-AUC ({active_roc_auc:.4f})")
        # Challenger must be strictly better to replace champion
        if roc_auc <= active_roc_auc:
            is_better = False
            
    # Save the model artifact to history
    os.makedirs(config.MODEL_HISTORY_DIR, exist_ok=True)
    versioned_model_path = os.path.join(config.MODEL_HISTORY_DIR, f'churn_model_{version_tag}.joblib')
    joblib.dump(best_model, versioned_model_path)
    print(f"Challenger model artifact saved to history: {versioned_model_path}")
    
    status = "deployed" if is_better else "rejected"
    
    # If challenger is better or this is the first model, deploy it
    if is_better:
        shutil.copy2(versioned_model_path, config.MODEL_PATH)
        print(f"Challenger PROMOTED to Champion! Active model updated at: {config.MODEL_PATH}")
    else:
        print(f"Challenger REJECTED. Active model remains baseline.")
        
    # Register model in registry
    model_info = {
        "version": version_label,
        "algorithm": best_base_algo,
        "lastTrained": datetime.now().strftime("%b %d, %Y"),
        "timestamp": datetime.now().isoformat(),
        "duration": duration_str,
        "samples": len(X_train),
        "validationSamples": len(X_test),
        "metrics": {
            "accuracy": round(accuracy * 100, 2),
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1": round(f1 * 100, 2),
            "roc_auc": round(roc_auc, 4),
            "confusion_matrix": conf_matrix
        },
        "configuration": {
            "algorithm": best_base_algo,
            "features": len(feature_columns),
            "tuning_method": tuning_method,
            "params": {k: v for k, v in best_params.items() if isinstance(v, (int, float, str, bool, list, dict, type(None)))}
        },
        "savedModel": config.MODEL_PATH if is_better else versioned_model_path,
        "savedVersionedModel": versioned_model_path,
        "status": status
    }
    
    model_registry.register_model(model_info)
    
    # Save training info json (backward compatible)
    if is_better:
        metrics_path = os.path.join(config.MODEL_DIR, 'training_info.json')
        with open(metrics_path, 'w') as f:
            json.dump(model_info, f, indent=2)
            
    print("--- Training Pipeline Ended ---")
    return model_info

if __name__ == '__main__':
    train_model()

