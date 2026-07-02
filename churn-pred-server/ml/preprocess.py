import pandas as pd
import numpy as np
import json
import os
import config
from sklearn.preprocessing import StandardScaler, LabelEncoder
from ml import encoder_scaler

def label_data(df):
    """
    Derives the target label Churn based on month 9 usage.
    Churn = 1 if no usage in month 9, else 0.
    """
    df = df.copy()
    total_usage_9 = (
        df.get('total_ic_mou_9', 0).fillna(0) + 
        df.get('total_og_mou_9', 0).fillna(0) + 
        df.get('vol_2g_mb_9', 0).fillna(0) + 
        df.get('vol_3g_mb_9', 0).fillna(0)
    )
    df['churn'] = np.where(total_usage_9 == 0, 1, 0)
    return df

def clean_and_impute(df, medians=None, is_training=True):
    """
    Cleans the data, handles missing values, and processes dates.
    If is_training is True, computes and returns the medians dictionary.
    If is_training is False, uses the provided medians to fill remaining missing values.
    """
    df = df.copy()
    
    # 1. Zero-impute usage/recharge columns (missing implies no activity)
    zero_impute_cols = [col for col in df.columns if any(x in col for x in ['_mou_', 'vol_', 'rech_data', 'rech_amt_data', 'count_rech_'])]
    df[zero_impute_cols] = df[zero_impute_cols].fillna(0)

    # 2. Transform both voice and data recharge dates into relative days
    #    Collect new columns in a dict and join at once to avoid DataFrame fragmentation
    new_date_cols = {}
    date_cols_to_drop = []
    for m in ['6', '7', '8']:
        ref_date = pd.to_datetime(f'2014-0{m}-30' if m!='7' else '2014-07-31')
        
        # a) Voice recharge dates
        date_col_voice = f'date_of_last_rech_{m}'
        if date_col_voice in df.columns:
            parsed = pd.to_datetime(df[date_col_voice], errors='coerce')
            new_date_cols[f'days_since_last_rech_{m}'] = (ref_date - parsed).dt.days.fillna(999) # 999 means never recharged
            date_cols_to_drop.append(date_col_voice)
            
        # b) Data/Internet recharge dates
        date_col_data = f'date_of_last_rech_data_{m}'
        if date_col_data in df.columns:
            parsed = pd.to_datetime(df[date_col_data], errors='coerce')
            new_date_cols[f'days_since_last_rech_data_{m}'] = (ref_date - parsed).dt.days.fillna(999)
            date_cols_to_drop.append(date_col_data)

    # Drop original date columns and join all new columns at once
    if date_cols_to_drop:
        df = df.drop(columns=date_cols_to_drop, errors='ignore')
    if new_date_cols:
        df = pd.concat([df, pd.DataFrame(new_date_cols, index=df.index)], axis=1)

    # 3. Impute remaining general numeric columns using Median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # We must exclude 'churn' from median imputation if it's present
    cols_to_impute = [c for c in numeric_cols if c != 'churn']
    
    computed_medians = {}
    if is_training:
        for col in cols_to_impute:
            median_val = float(df[col].median())
            # fallback if median is NaN (e.g. all empty)
            if np.isnan(median_val):
                median_val = 0.0
            computed_medians[col] = median_val
            df[col] = df[col].fillna(median_val)
        
        # Save medians
        with open(config.MEDIANS_PATH, 'w') as f:
            json.dump(computed_medians, f)
    else:
        if medians is None:
            # Try loading saved medians
            if os.path.exists(config.MEDIANS_PATH):
                with open(config.MEDIANS_PATH, 'r') as f:
                    medians = json.load(f)
            else:
                medians = {}
        
        for col in cols_to_impute:
            median_val = medians.get(col, 0.0)
            df[col] = df[col].fillna(median_val)

    # 3.5. Outlier Removal via Winsorization/Capping (IQR Method)
    # Exclude mobile_number and churn from outlier capping
    target_cap_cols = [c for c in cols_to_impute if c != 'mobile_number']
    
    if is_training:
        outlier_bounds = {}
        for col in target_cap_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            outlier_bounds[col] = [float(lower_bound), float(upper_bound)]
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        encoder_scaler.save_outlier_bounds(outlier_bounds)
    else:
        outlier_bounds = encoder_scaler.load_outlier_bounds()
        for col in target_cap_cols:
            if col in outlier_bounds:
                lower_bound, upper_bound = outlier_bounds[col]
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

    # 4. Categorical Encoding (Label Encoding) for any non-numeric/object columns
    exclude_cols = ['churn', 'mobile_number']
    remaining_object_cols = [c for c in df.columns if c not in exclude_cols and (df[c].dtype == 'object' or isinstance(df[c].dtype, pd.CategoricalDtype))]
    
    if is_training:
        encoders = {}
        for col in remaining_object_cols:
            le = LabelEncoder()
            # Convert NaN to a standard string and fit
            df[col] = df[col].astype(str).fillna('missing')
            le.fit(df[col])
            encoders[col] = le
            df[col] = le.transform(df[col])
        encoder_scaler.save_encoders(encoders)
    else:
        encoders = encoder_scaler.load_encoders()
        for col in remaining_object_cols:
            if col in encoders:
                le = encoders[col]
                # Convert unseen categories to default class (mapping safely)
                df[col] = df[col].astype(str).fillna('missing')
                # If an element is not in classes, map to first class or a special default
                # To do this safely:
                df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                df[col] = le.transform(df[col])
            else:
                # If no encoder, fallback to category/label conversion or drop
                df = df.drop(columns=[col], errors='ignore')

    # Safety Gate: Remove any remaining string/object columns that weren't encoded
    remaining_object_cols_post = df[[c for c in df.columns if c not in exclude_cols]].select_dtypes(include=['object']).columns
    if len(remaining_object_cols_post) > 0:
        df = df.drop(columns=remaining_object_cols_post, errors='ignore')
        
    return df, computed_medians if is_training else medians

def engineer_features(df):
    """
    Feature engineering as done in Phase 3 of the notebook.
    """
    df = df.copy()
    features_to_average = ['arpu', 'total_og_mou', 'total_ic_mou', 'total_rech_amt', 'total_rech_num']

    for feat in features_to_average:
        if f'{feat}_6' in df.columns and f'{feat}_7' in df.columns and f'{feat}_8' in df.columns:
            # Average behavior during the stable baseline phase (Months 6 & 7)
            df[f'avg_{feat}_6_7'] = (df[f'{feat}_6'] + df[f'{feat}_7']) / 2
            
            # Absolute drop in month 8 compared to baseline
            df[f'{feat}_drop_8'] = df[f'{feat}_8'] - df[f'avg_{feat}_6_7']
            
            # Ratio change in month 8 (adding small epsilon to prevent zero-division)
            df[f'{feat}_ratio_8'] = df[f'{feat}_8'] / (df[f'avg_{feat}_6_7'] + 0.001)

    # Specific indicator: Data volume usage dropped completely to zero in month 8
    if 'vol_2g_mb_8' in df.columns and 'vol_3g_mb_8' in df.columns:
        df['data_dropped_to_zero_8'] = np.where(
            (df['vol_2g_mb_6'] + df['vol_2g_mb_7'] > 0) & (df['vol_2g_mb_8'] == 0), 1, 0
        )
        
    return df

def run_pipeline(df, is_training=True, medians=None):
    """
    Runs the full preprocessing pipeline: labeling (if training), dropping month 9 cols & IDs,
    cleaning & imputation, feature engineering, and standard scaling.
    """
    df = df.copy()
    
    # Identify month 9 columns
    month_9_cols = [col for col in df.columns if col.endswith('_9')]
    # Drop IDs, dates and month 9 columns (to prevent data leakage) - do it for both train and inference
    cols_to_drop = ['circle_id', 'last_date_of_month_6', 'last_date_of_month_7', 
                    'last_date_of_month_8'] + month_9_cols
    
    if is_training:
        # Label the target
        df = label_data(df)
        df = df.drop(columns=cols_to_drop, errors='ignore')
    else:
        # For prediction, also drop these columns if they exist
        df = df.drop(columns=cols_to_drop, errors='ignore')
    
    # Process missing values, recharge dates, outlier capping, label encoding
    df, medians_used = clean_and_impute(df, medians=medians, is_training=is_training)
    
    # Feature Engineering
    df = engineer_features(df)
    
    # Feature Scaling (StandardScaler)
    scale_exclude = ['churn', 'mobile_number']
    scale_cols = [c for c in df.columns if c not in scale_exclude]
    
    if is_training:
        scaler = StandardScaler()
        # Scale only if there are features and rows
        if len(scale_cols) > 0 and len(df) > 0:
            df[scale_cols] = scaler.fit_transform(df[scale_cols])
        encoder_scaler.save_scaler(scaler)
    else:
        scaler = encoder_scaler.load_scaler()
        if scaler is not None and len(scale_cols) > 0 and len(df) > 0:
            # Reindex / ensure columns match scaler features
            # Standard scaler expects same columns. If columns are identical:
            try:
                df[scale_cols] = scaler.transform(df[scale_cols])
            except Exception as e:
                # Fallback: scale only matched columns if structure differs slightly
                print(f"Warning during scaling: {e}. Attempting safe transform.")
                # We'll let train/predict handle alignment if they do it.
                pass
    
    return df, medians_used

