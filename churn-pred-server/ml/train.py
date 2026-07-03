import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support, confusion_matrix
import joblib
import shutil
import json
import os
from datetime import datetime
import time
import optuna

import config
from ml import preprocess, data_ingestion, feature_selection, threshold_optimizer
from ml import model_registry

def clean_params(params_dict):
    """
    Cleans hyperparameter dictionary to ensure it contains only JSON-serializable primitives,
    and replaces float('nan')/np.nan with None (null) to maintain strict JSON compliance.
    """
    import math
    cleaned = {}
    for k, v in params_dict.items():
        if isinstance(v, float) and math.isnan(v):
            cleaned[k] = None
        elif isinstance(v, (int, float, str, bool, type(None))):
            cleaned[k] = v
        elif isinstance(v, list):
            cleaned_list = []
            for x in v:
                if isinstance(x, float) and math.isnan(x):
                    cleaned_list.append(None)
                elif isinstance(x, (int, float, str, bool, type(None))):
                    cleaned_list.append(x)
                else:
                    cleaned_list.append(str(x))
            cleaned[k] = cleaned_list
        elif isinstance(v, dict):
            cleaned_dict = {}
            for nk, nv in v.items():
                if isinstance(nv, float) and math.isnan(nv):
                    cleaned_dict[nk] = None
                elif isinstance(nv, (int, float, str, bool, type(None))):
                    cleaned_dict[nk] = nv
                else:
                    cleaned_dict[nk] = str(nv)
            cleaned[k] = cleaned_dict
        else:
            cleaned[k] = str(v)
    return cleaned

def train_model(hyperparams=None, tuning_method='random', target_algorithm=None, balance_method='smote'):
    """
    Trains and evaluates Random Forest, XGBoost, ANN, VotingEnsemble, and StackingEnsemble.
    Runs StratifiedGroupKFold Cross-Validation, selects the best baseline model,
    runs hyperparameter tuning (Grid, Random, or Bayesian/Optuna search),
    optimizes decision threshold, and performs a Champion-Challenger validation.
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
    
    # 3. Customer-level split (GroupShuffleSplit ensures no customer data leakage)
    print("Performing customer-level train-test split...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    train_groups = groups.iloc[train_idx]
    
    # Handle class imbalance for training (for CV & initial baselines)
    X_train_balanced, y_train_balanced = X_train.copy(), y_train.copy()
    estimated_weight = 1.0
    
    if balance_method == 'smote':
        print("Applying SMOTE to address class imbalance...")
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            print(f"Class distribution after SMOTE (train): {np.bincount(y_train_balanced)}")
            estimated_weight = 1.0
        except Exception as e:
            print(f"Error applying SMOTE: {e}. Falling back to class weighting.")
            balance_method = 'class_weight'
            
    if balance_method == 'class_weight' or balance_method == 'none':
        num_negative = np.sum(y_train == 0)
        num_positive = np.sum(y_train == 1)
        estimated_weight = float(num_negative) / float(num_positive) if num_positive > 0 else 1.0

    # 3.5 Feature Selection
    fs_method = getattr(config, 'FEATURE_SELECTION_METHOD', 'importance')
    fs_n = getattr(config, 'FEATURE_SELECTION_N', 30)
    print(f"Applying feature selection ({fs_method}, targeting {fs_n} features)...")
    selected_cols = feature_selection.run_feature_selection(
        X_train_balanced, 
        y_train_balanced, 
        method=fs_method, 
        n_features=fs_n
    )
    
    # Subset features
    X_train = X_train[selected_cols]
    X_test = X_test[selected_cols]
    X_train_balanced = X_train_balanced[selected_cols]
    feature_columns = selected_cols
    
    # Save the selected feature columns list
    with open(config.FEATURE_COLS_PATH, 'w') as f:
        json.dump(feature_columns, f, indent=2)

    # 4. Multi-Model Initialization & Baseline Evaluation
    print("Evaluating baseline models (XGBoost, Random Forest, ANN, Voting, Stacking)...")
    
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
    # d) Voting Classifier
    voting_clf = VotingClassifier(
        estimators=[
            ('xgb', xgb_base),
            ('rf', rf_base),
            ('ann', ann_base)
        ],
        voting='soft'
    )
    # e) Stacking Classifier
    stacking_clf = StackingClassifier(
        estimators=[
            ('xgb', xgb_base),
            ('rf', rf_base),
            ('ann', ann_base)
        ],
        final_estimator=LogisticRegression(random_state=42),
        cv=2,
        n_jobs=-1
    )
    
    baselines = {
        'XGBoost': xgb_base,
        'RandomForest': rf_base,
        'ANN': ann_base,
        'VotingEnsemble': voting_clf,
        'StackingEnsemble': stacking_clf
    }
    
    best_base_algo = None
    best_base_score = -1.0
    
    # Speed check: if we specify target_algorithm, we only evaluate/tune that one.
    eval_algos = [target_algorithm] if target_algorithm in baselines else baselines.keys()
    
    # We evaluate algorithms using 3-fold StratifiedGroupKFold CV on the training set
    cv_results = {}
    for algo_name in eval_algos:
        model = baselines[algo_name]
        print(f"Running 3-fold CV for baseline {algo_name}...")
        t0 = time.time()
        
        sgkf = StratifiedGroupKFold(n_splits=3)
        scores = []
        for cv_train_idx, cv_val_idx in sgkf.split(X_train, y_train, groups=train_groups):
            X_cv_tr, X_cv_val = X_train.iloc[cv_train_idx], X_train.iloc[cv_val_idx]
            y_cv_tr, y_cv_val = y_train.iloc[cv_train_idx], y_train.iloc[cv_val_idx]
            
            if balance_method == 'smote':
                try:
                    from imblearn.over_sampling import SMOTE
                    smote = SMOTE(random_state=42)
                    X_cv_tr, y_cv_tr = smote.fit_resample(X_cv_tr, y_cv_tr)
                except Exception:
                    pass
            
            from sklearn.base import clone
            cv_model = clone(model)
            cv_model.fit(X_cv_tr, y_cv_tr)
            cv_probs = cv_model.predict_proba(X_cv_val)[:, 1]
            scores.append(roc_auc_score(y_cv_val, cv_probs))
            
        mean_score = float(np.mean(scores))
        std_score = float(np.std(scores))
        cv_results[algo_name] = {"mean": mean_score, "std": std_score}
        print(f"Baseline {algo_name} CV ROC-AUC: {mean_score:.4f} ± {std_score:.4f} (took {time.time()-t0:.1f}s)")
        
        if mean_score > best_base_score:
            best_base_score = mean_score
            best_base_algo = algo_name
            
    print(f"Best performing baseline algorithm (CV): {best_base_algo} with ROC-AUC = {best_base_score:.4f}")
    
    # 5. Hyperparameter Tuning on the best baseline algorithm
    best_model = None
    best_params = {}
    
    if tuning_method in ['random', 'grid'] and best_base_algo not in ['VotingEnsemble', 'StackingEnsemble']:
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
        
    elif tuning_method == 'bayesian' and best_base_algo not in ['VotingEnsemble', 'StackingEnsemble']:
        print(f"Running Bayesian hyperparameter tuning (Optuna) for {best_base_algo}...")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        
        def objective(trial):
            if best_base_algo == 'XGBoost':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 150),
                    'max_depth': trial.suggest_int('max_depth', 3, 8),
                    'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.2, log=True),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'scale_pos_weight': estimated_weight,
                    'eval_metric': 'logloss',
                    'random_state': 42,
                    'n_jobs': -1
                }
                model = xgb.XGBClassifier(**params)
            elif best_base_algo == 'RandomForest':
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 150),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
                    'class_weight': 'balanced' if balance_method != 'smote' else None,
                    'random_state': 42,
                    'n_jobs': -1
                }
                model = RandomForestClassifier(**params)
            else: # ANN
                params = {
                    'hidden_layer_sizes': trial.suggest_categorical('hidden_layer_sizes', [(50,), (50, 50), (100,)]),
                    'alpha': trial.suggest_float('alpha', 1e-5, 1e-2, log=True),
                    'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-1, log=True),
                    'max_iter': 15,
                    'early_stopping': True,
                    'random_state': 42
                }
                model = MLPClassifier(**params)
                
            sgkf = StratifiedGroupKFold(n_splits=2)
            scores = []
            for cv_train_idx, cv_val_idx in sgkf.split(X_train, y_train, groups=train_groups):
                X_cv_tr, X_cv_val = X_train.iloc[cv_train_idx], X_train.iloc[cv_val_idx]
                y_cv_tr, y_cv_val = y_train.iloc[cv_train_idx], y_train.iloc[cv_val_idx]
                
                if balance_method == 'smote':
                    try:
                        from imblearn.over_sampling import SMOTE
                        smote = SMOTE(random_state=42)
                        X_cv_tr, y_cv_tr = smote.fit_resample(X_cv_tr, y_cv_tr)
                    except Exception:
                        pass
                        
                model.fit(X_cv_tr, y_cv_tr)
                cv_probs = model.predict_proba(X_cv_val)[:, 1]
                scores.append(roc_auc_score(y_cv_val, cv_probs))
                
            return np.mean(scores)
            
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=10)
        best_params = study.best_params
        print(f"Optuna optimization completed. Best params: {best_params}")
        
        if best_base_algo == 'XGBoost':
            best_model = xgb.XGBClassifier(
                **best_params, 
                scale_pos_weight=estimated_weight, 
                eval_metric='logloss', 
                random_state=42, 
                n_jobs=-1
            )
        elif best_base_algo == 'RandomForest':
            best_model = RandomForestClassifier(
                **best_params, 
                class_weight='balanced' if balance_method != 'smote' else None, 
                random_state=42, 
                n_jobs=-1
            )
        else:
            best_model = MLPClassifier(
                **best_params, 
                max_iter=15, 
                early_stopping=True, 
                random_state=42
            )
    else:
        print("Tuning skipped or best model is an ensemble. Using base configuration.")
        best_model = baselines[best_base_algo]
        if hasattr(best_model, 'get_params'):
            best_params = best_model.get_params()
            
    # Fit the best model on full training data
    print(f"Fitting final model for {best_base_algo}...")
    best_model.fit(X_train_balanced, y_train_balanced)
    
    # 6. Evaluate Challenger Model
    y_pred_proba = best_model.predict_proba(X_test)[:, 1]
    
    # Optimize classification threshold
    optimal_threshold = threshold_optimizer.optimize_threshold(y_test, y_pred_proba)
    y_pred = (y_pred_proba >= optimal_threshold).astype(int)
    
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    accuracy = float(np.mean(y_test == y_pred))
    roc_auc = float(roc_auc_score(y_test, y_pred_proba))
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()
    
    # Generate Precision-Recall curve
    from sklearn.metrics import precision_recall_curve
    prec_pts, rec_pts, thresh_pts = precision_recall_curve(y_test, y_pred_proba)
    # Downsample PR curve points to 50 points to keep metadata small
    step = max(1, len(prec_pts) // 50)
    pr_curve_data = [{"precision": float(p), "recall": float(r)} for p, r in zip(prec_pts[::step], rec_pts[::step])]
    
    # Compute threshold curves
    threshold_curves = threshold_optimizer.compute_threshold_curve(y_test, y_pred_proba, steps=50)
    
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
            "confusion_matrix": conf_matrix,
            "optimal_threshold": round(optimal_threshold, 4),
            "cv_results": cv_results,
            "pr_curve": pr_curve_data,
            "threshold_curves": threshold_curves
        },
        "configuration": {
            "algorithm": best_base_algo,
            "features": len(feature_columns),
            "tuning_method": tuning_method,
            "params": clean_params(best_params)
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
