import pandas as pd
import numpy as np

def compute_quality_report(df):
    """
    Analyzes the DataFrame and returns a data quality report with missing rates,
    outlier rates, duplicates, class balance, and a final data readiness score.
    """
    total_rows = len(df)
    if total_rows == 0:
        return {
            "total_rows": 0,
            "overall_score": 0,
            "is_ready": False,
            "issues": ["Dataset is empty."]
        }

    # 1. Completeness Check
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / total_rows) * 100
    avg_missing_pct = float(missing_pct.mean())
    completeness_score = max(0.0, 100.0 - avg_missing_pct)

    # 2. Duplicate Check
    duplicate_count = int(df.duplicated().sum())
    duplicate_pct = (duplicate_count / total_rows) * 100
    duplicate_score = max(0.0, 100.0 - duplicate_pct)

    # 3. Outlier Check (IQR method on numeric columns)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    # Exclude IDs/targets from outlier checking
    exclude = ['mobile_number', 'churn', 'circle_id']
    target_cols = [c for c in numeric_cols if c not in exclude]
    
    outlier_counts = {}
    total_outliers = 0
    total_numeric_values = 0
    
    for col in target_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = df[(df[col] < lower) | (df[col] > upper)]
            count = len(outliers)
            outlier_counts[col] = count
            total_outliers += count
            total_numeric_values += total_rows
            
    outlier_rate = (total_outliers / total_numeric_values * 100) if total_numeric_values > 0 else 0.0
    outlier_score = max(0.0, 100.0 - (outlier_rate * 5.0)) # penalize outliers but scale appropriately

    # 4. Class Balance Check
    churn_info = {}
    if 'churn' in df.columns or 'total_ic_mou_9' in df.columns:
        # Check if labeled already, if not try to label temporarily to inspect balance
        temp_df = df
        if 'churn' not in df.columns:
            # Import label_data locally to prevent circular imports
            from ml.preprocess import label_data
            try:
                temp_df = label_data(df)
            except Exception:
                pass
        
        if 'churn' in temp_df.columns:
            class_counts = temp_df['churn'].value_counts()
            retained = int(class_counts.get(0, 0))
            churned = int(class_counts.get(1, 0))
            total_labeled = retained + churned
            
            if total_labeled > 0:
                churn_rate = (churned / total_labeled) * 100
                churn_info = {
                    "retained": retained,
                    "churned": churned,
                    "churn_rate": round(churn_rate, 2),
                    "imbalance_ratio": round(retained / max(1, churned), 2)
                }

    # 5. Compute overall weighted score
    overall_score = round(
        (completeness_score * 0.5) + 
        (duplicate_score * 0.3) + 
        (outlier_score * 0.2), 
        2
    )

    # 6. Readiness status and actionable issues list
    issues = []
    if avg_missing_pct > 15.0:
        issues.append(f"High missing rate: average {avg_missing_pct:.2f}% missing values.")
    if duplicate_pct > 5.0:
        issues.append(f"High duplicates: {duplicate_pct:.2f}% of rows are identical copies.")
    if total_rows < 1000:
        issues.append(f"Small dataset: only {total_rows} records. Recommended is at least 5000.")
    if churn_info and churn_info["churn_rate"] < 2.0:
        issues.append(f"Severe class imbalance: churn rate is only {churn_info['churn_rate']:.2f}%. Model might struggle to learn.")

    is_ready = len(issues) == 0 and overall_score >= 70.0

    return {
        "total_rows": total_rows,
        "overall_score": overall_score,
        "is_ready": is_ready,
        "completeness_score": round(completeness_score, 2),
        "duplicate_score": round(duplicate_score, 2),
        "outlier_score": round(outlier_score, 2),
        "average_missing_pct": round(avg_missing_pct, 2),
        "duplicate_count": duplicate_count,
        "duplicate_pct": round(duplicate_pct, 2),
        "outlier_rate": round(outlier_rate, 2),
        "class_balance": churn_info,
        "issues": issues
    }
