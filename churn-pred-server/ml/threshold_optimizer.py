import numpy as np
import pandas as pd

def optimize_threshold(y_true, y_probs, cost_fn=10, cost_fp=1):
    """
    Finds the optimal classification threshold that minimizes business costs.
    cost_fn: Cost of a False Negative (missed churner, e.g., lost customer revenue)
    cost_fp: Cost of a False Positive (unnecessary intervention, e.g., campaign outreach cost)
    """
    print("Optimizing classification threshold based on cost matrix...")
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    min_cost = float('inf')
    
    y_true = np.array(y_true)
    y_probs = np.array(y_probs)
    
    for t in thresholds:
        y_pred = (y_probs >= t).astype(int)
        
        # FN: y_true is 1, y_pred is 0
        fn = np.sum((y_true == 1) & (y_pred == 0))
        # FP: y_true is 0, y_pred is 1
        fp = np.sum((y_true == 0) & (y_pred == 1))
        
        cost = fn * cost_fn + fp * cost_fp
        if cost < min_cost:
            min_cost = cost
            best_threshold = float(t)
            
    print(f"Optimal threshold found: {best_threshold:.4f} with cost: {min_cost}")
    return best_threshold

def compute_threshold_curve(y_true, y_probs, steps=100):
    """
    Computes precision, recall, F1, and business cost at various threshold levels.
    """
    thresholds = np.linspace(0.0, 1.0, steps)
    curve_data = []
    
    y_true = np.array(y_true)
    y_probs = np.array(y_probs)
    
    # Default costs
    cost_fn = 10
    cost_fp = 1
    
    for t in thresholds:
        y_pred = (y_probs >= t).astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        cost = fn * cost_fn + fp * cost_fp
        
        curve_data.append({
            "threshold": float(t),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "business_cost": float(cost)
        })
        
    return curve_data

def get_business_metrics(predictions_list, avg_revenue=500):
    """
    Calculates estimated financial impact, revenue at risk, and campaign ROI.
    """
    total_customers = len(predictions_list)
    high_risk_count = 0
    medium_risk_count = 0
    
    for p in predictions_list:
        risk = str(p.get('risk_level') or p.get('riskLevel') or '').lower()
        if risk == 'high':
            high_risk_count += 1
        elif risk == 'medium':
            medium_risk_count += 1
            
    # Calculate revenue at risk (High and Medium risk customers)
    revenue_at_risk = (high_risk_count * avg_revenue) + (medium_risk_count * 0.5 * avg_revenue)
    
    # Save rate estimate: assume we save 25% of High risk and 15% of Medium risk through targeted campaigns
    saved_count = (high_risk_count * 0.25) + (medium_risk_count * 0.15)
    estimated_saved_revenue = saved_count * avg_revenue
    
    # Campaign cost: outreach to high/medium risk is $15 per customer
    campaign_cost = (high_risk_count + medium_risk_count) * 15
    
    # ROI: (Estimated Saved Revenue - Campaign Cost) / Campaign Cost
    roi = (estimated_saved_revenue - campaign_cost) / campaign_cost if campaign_cost > 0 else 0.0
    
    return {
        "revenue_at_risk": round(float(revenue_at_risk), 2),
        "estimated_saved_revenue": round(float(estimated_saved_revenue), 2),
        "average_customer_value": float(avg_revenue),
        "campaign_cost_est": round(float(campaign_cost), 2),
        "estimated_roi": round(float(roi * 100), 2)
    }
