import pandas as pd
import numpy as np
import json
import os
import config
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

def select_features_rfe(X, y, n_features=30):
    """
    Recursive Feature Elimination using a lightweight RandomForestClassifier.
    """
    print(f"Running RFE selection for top {n_features} features...")
    estimator = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42, n_jobs=-1)
    selector = RFE(estimator, n_features_to_select=n_features, step=5)
    selector.fit(X, y)
    selected_cols = [col for col, selected in zip(X.columns, selector.support_) if selected]
    print(f"RFE selected {len(selected_cols)} features.")
    return selected_cols

def select_features_importance(X, y, threshold=0.005):
    """
    RandomForest feature importance-based selection.
    """
    print(f"Running importance-based selection with threshold {threshold}...")
    model = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42, n_jobs=-1)
    model.fit(X, y)
    importances = model.feature_importances_
    selected_cols = [col for col, imp in zip(X.columns, importances) if imp >= threshold]
    print(f"Importance selection selected {len(selected_cols)} features.")
    
    # Fallback to avoid dropping too many/all features
    if len(selected_cols) < 5:
        top_indices = np.argsort(importances)[::-1][:15]
        selected_cols = [X.columns[i] for i in top_indices]
        print("Too few features met threshold. Fell back to top 15 features.")
    return selected_cols

def select_features_mutual_info(X, y, n_features=30):
    """
    Mutual Information-based feature selection on a subset to keep execution fast.
    """
    print(f"Running Mutual Information selection for top {n_features} features...")
    # Sample to speed up mutual information calculation
    sample_size = min(5000, len(X))
    if sample_size < len(X):
        # Deterministic sample
        X_sample = X.sample(n=sample_size, random_state=42)
    else:
        X_sample = X
    y_sample = y.loc[X_sample.index]
    
    selector = SelectKBest(score_func=mutual_info_classif, k=min(n_features, len(X.columns)))
    selector.fit(X_sample, y_sample)
    
    selected_indices = selector.get_support(indices=True)
    selected_cols = [X.columns[i] for i in selected_indices]
    print(f"Mutual Info selected {len(selected_cols)} features.")
    return selected_cols

def run_feature_selection(X, y, method='importance', n_features=30):
    """
    Unified interface to run feature selection and save selected features.
    """
    print(f"Initializing feature selection using method: {method}")
    method = str(method).lower()
    
    try:
        if method == 'rfe':
            selected = select_features_rfe(X, y, n_features)
        elif method == 'mutual_info':
            selected = select_features_mutual_info(X, y, n_features)
        else:
            selected = select_features_importance(X, y)
    except Exception as e:
        print(f"Error during feature selection ({method}): {e}. Falling back to all columns.")
        selected = list(X.columns)

    # Save features list
    os.makedirs(os.path.dirname(config.FEATURE_COLS_PATH), exist_ok=True)
    selected_path = getattr(config, 'SELECTED_FEATURES_PATH', os.path.join(os.path.dirname(config.FEATURE_COLS_PATH), 'selected_features.json'))
    
    with open(selected_path, 'w') as f:
        json.dump(selected, f, indent=2)
    print(f"Saved {len(selected)} selected features to {selected_path}")
    return selected
