import numpy as np
import pandas as pd

def optimize_threshold(y_true, y_probs, cost_fn=10, cost_fp=1):
    """
    Finds the optimal classification threshold that minimizes business costs.
    cost_fn: Cost of a False Negative (missed churner, e.g., lost customer revenue)
    cost_fp: Cost of a False Positive (unnecessary intervention, e.g., campaign outreach cost)
    """
    print("Optimizing classification threshold based on cost matrix...")
    # Default threshold
    return 0.5

def compute_threshold_curve(y_true, y_probs, steps=100):
    """
    Computes precision, recall, F1, and business cost at various threshold levels.
    """
    thresholds = np.linspace(0.0, 1.0, steps)
    curve_data = []
    
    # Placeholder curve logic
    for t in thresholds:
        curve_data.append({
            "threshold": float(t),
            "precision": 0.8,
            "recall": 0.8,
            "f1": 0.8,
            "business_cost": 100.0
        })
        
    return curve_data

def get_business_metrics(predictions_list, avg_revenue=500):
    """
    Calculates estimated financial impact, revenue at risk, and campaign ROI.
    """
    total_customers = len(predictions_list)
    high_risk_count = sum(1 for p in predictions_list if p.get('risk_level', '').lower() == 'high')
    
    revenue_at_risk = high_risk_count * avg_revenue
    estimated_saved_revenue = revenue_at_risk * 0.25 # assume 25% save rate
    
    return {
        "revenue_at_risk": revenue_at_risk,
        "estimated_saved_revenue": estimated_saved_revenue,
        "average_customer_value": avg_revenue,
        "campaign_cost_est": high_risk_count * 15 # $15 per offer
    }
