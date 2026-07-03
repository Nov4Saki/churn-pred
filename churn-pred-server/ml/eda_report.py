import pandas as pd
import numpy as np

def generate_eda_report(df):
    """
    Analyzes behavior data and returns a structured EDA report JSON.
    Handles target labeling internally if 'churn' is not yet present.
    """
    total_customers = len(df)
    if total_customers == 0:
        return {"error": "Empty dataset"}

    # 1. Target Labeling (if not present)
    df = df.copy()
    if 'churn' not in df.columns:
        from ml.preprocess import label_data
        try:
            df = label_data(df)
        except Exception as e:
            return {"error": f"Failed to label target for EDA: {e}"}

    # 2. Churn Distribution
    churn_counts = df['churn'].value_counts()
    retained = int(churn_counts.get(0, 0))
    churned = int(churn_counts.get(1, 0))
    churn_rate = (churned / total_customers * 100) if total_customers > 0 else 0.0

    # 3. Monthly Trends by Churn Status
    # We analyze ARPU, Total MOU (voice), and Total Recharge Amount across months 6, 7, 8
    # segmented by Churn vs Retained
    metrics = {
        'arpu': ['arpu_6', 'arpu_7', 'arpu_8'],
        'mou': ['total_og_mou_6', 'total_og_mou_7', 'total_og_mou_8'],
        'rech_amt': ['total_rech_amt_6', 'total_rech_amt_7', 'total_rech_amt_8']
    }
    
    monthly_trends = {}
    for name, cols in metrics.items():
        # Ensure all columns exist
        existing_cols = [c for c in cols if c in df.columns]
        if len(existing_cols) == 3:
            retained_means = df[df['churn'] == 0][existing_cols].mean().tolist()
            churned_means = df[df['churn'] == 1][existing_cols].mean().tolist()
            monthly_trends[name] = {
                "months": ["Jun", "Jul", "Aug"],
                "retained": [round(val, 2) for val in retained_means],
                "churned": [round(val, 2) for val in churned_means]
            }

    # 4. Churn by Subscription Tier (defined by arpu_8)
    from api.routes import get_subscription_tier
    df['subscription_tier'] = df['arpu_8'].apply(get_subscription_tier)
    tier_counts = df.groupby('subscription_tier')['churn'].agg(['count', 'sum'])
    subscription_churn = []
    for tier in ["Basic", "Standard", "Premium", "Enterprise"]:
        if tier in tier_counts.index:
            count = int(tier_counts.loc[tier, 'count'])
            churned_in_tier = int(tier_counts.loc[tier, 'sum'])
            rate = round(churned_in_tier / count * 100, 2) if count > 0 else 0.0
            subscription_churn.append({
                "tier": tier,
                "count": count,
                "churned": churned_in_tier,
                "rate": rate
            })

    # 5. Churn by Tenure Cohort (aon is Age on Network in days)
    tenure_churn = []
    if 'aon' in df.columns:
        df['tenure_years'] = df['aon'] / 365.0
        # Define cohorts
        conditions = [
            (df['tenure_years'] < 1),
            (df['tenure_years'] >= 1) & (df['tenure_years'] < 2),
            (df['tenure_years'] >= 2) & (df['tenure_years'] < 4),
            (df['tenure_years'] >= 4)
        ]
        cohort_labels = ["< 1 Year", "1-2 Years", "2-4 Years", "4+ Years"]
        df['tenure_cohort'] = np.select(conditions, cohort_labels, default="Unknown")
        
        cohort_groups = df.groupby('tenure_cohort')['churn'].agg(['count', 'sum'])
        for label in cohort_labels:
            if label in cohort_groups.index:
                count = int(cohort_groups.loc[label, 'count'])
                churned_in_cohort = int(cohort_groups.loc[label, 'sum'])
                rate = round(churned_in_cohort / count * 100, 2) if count > 0 else 0.0
                tenure_churn.append({
                    "cohort": label,
                    "count": count,
                    "churned": churned_in_cohort,
                    "rate": rate
                })

    # 6. Top Feature Correlations with Churn
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    exclude = ['mobile_number', 'churn', 'circle_id']
    target_cols = [c for c in numeric_cols if c not in exclude]
    
    correlations = []
    if len(target_cols) > 0:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            corrs = df[target_cols].corrwith(df['churn']).dropna()
        # Get top positive and negative correlations
        top_corrs = corrs.abs().sort_values(ascending=False).head(10)
        for col in top_corrs.index:
            correlations.append({
                "feature": col,
                "correlation": round(corrs[col], 4)
            })

    # 7. Bias & Fairness Check (Usage-based segments)
    # Check if low-spend or low-data users have disproportionately high churn rates
    bias_check = {}
    if 'arpu_8' in df.columns:
        median_spend = df['arpu_8'].median()
        df['spend_segment'] = np.where(df['arpu_8'] >= median_spend, 'High Spend', 'Low Spend')
        spend_groups = df.groupby('spend_segment')['churn'].agg(['count', 'sum'])
        
        segments = []
        for seg in ['High Spend', 'Low Spend']:
            if seg in spend_groups.index:
                count = int(spend_groups.loc[seg, 'count'])
                churned_in_seg = int(spend_groups.loc[seg, 'sum'])
                rate = round(churned_in_seg / count * 100, 2) if count > 0 else 0.0
                segments.append({
                    "segment": seg,
                    "count": count,
                    "churned": churned_in_seg,
                    "rate": rate
                })
        
        # Calculate disparate impact / churn ratio
        low_rate = next((s['rate'] for s in segments if s['segment'] == 'Low Spend'), 0.0)
        high_rate = next((s['rate'] for s in segments if s['segment'] == 'High Spend'), 0.0)
        disparity_ratio = round(low_rate / max(0.1, high_rate), 2)
        
        bias_check = {
            "segments": segments,
            "disparity_ratio": disparity_ratio,
            "finding": f"Low-spend customers churn at a rate {disparity_ratio}x higher than high-spend customers."
        }

    # 8. Key Automated Findings
    findings = []
    findings.append(f"The baseline customer churn rate is {churn_rate:.2f}%, indicating a significant class imbalance (~{100 - churn_rate:.1f}% retention).")
    
    if len(correlations) > 0:
        top_neg = [c for c in correlations if c['correlation'] < 0]
        if top_neg:
            findings.append(f"Strongest negative correlate with churn is '{top_neg[0]['feature']}' ({top_neg[0]['correlation']}), showing that higher values in this feature significantly reduce churn risk.")
        top_pos = [c for c in correlations if c['correlation'] > 0]
        if top_pos:
            findings.append(f"Strongest positive correlate with churn is '{top_pos[0]['feature']}' ({top_pos[0]['correlation']}), indicating a usage spike that is strongly associated with customer turnover.")

    if len(tenure_churn) > 0:
        newcomer_rate = next((t['rate'] for t in tenure_churn if t['cohort'] == '< 1 Year'), 0.0)
        veteran_rate = next((t['rate'] for t in tenure_churn if t['cohort'] == '4+ Years'), 0.0)
        if newcomer_rate > veteran_rate:
            findings.append(f"New customers (< 1 Year tenure) churn at a rate of {newcomer_rate:.2f}%, which is higher than established customers ({veteran_rate:.2f}%).")

    return {
        "summary": {
            "total_customers": total_customers,
            "retained": retained,
            "churned": churned,
            "churn_rate": round(churn_rate, 2)
        },
        "monthly_trends": monthly_trends,
        "subscription_churn": subscription_churn,
        "tenure_churn": tenure_churn,
        "correlations": correlations,
        "bias_check": bias_check,
        "findings": findings
    }
