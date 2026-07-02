import sqlite3
import os
import config
from datetime import datetime

def get_connection():
    """
    Returns a connection to the SQLite database.
    """
    return sqlite3.connect(config.DATABASE_PATH)

def init_db():
    """
    Initializes the database and creates the predictions table if it doesn't exist.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        customer_id TEXT,
        prediction INTEGER,
        probability REAL,
        risk_level TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        batch_id TEXT
    )
    """)
    conn.commit()
    conn.close()
    print(f"SQLite Database initialized at: {config.DATABASE_PATH}")

def store_predictions(predictions_list, batch_id=None):
    """
    Bulk stores prediction results into the database.
    predictions_list: list of dicts with keys:
      - 'customer_id' (or 'id')
      - 'prediction'
      - 'probability'
      - 'risk_level' (or 'riskLevel')
    """
    if not batch_id:
        batch_id = f"batch-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        
    conn = get_connection()
    cursor = conn.cursor()
    
    rows = []
    for pred in predictions_list:
        cust_id = pred.get('customer_id') or pred.get('id') or 'Unknown'
        prediction_val = int(pred.get('prediction', 0))
        prob_val = float(pred.get('probability', 0.0))
        risk_val = pred.get('risk_level') or pred.get('riskLevel') or 'Low'
        # Format risk level consistently: capitalize first letter (e.g. High, Medium, Low)
        risk_val = risk_val.capitalize()
        
        rows.append((cust_id, prediction_val, prob_val, risk_val, batch_id))
        
    cursor.executemany("""
    INSERT INTO predictions (customer_id, prediction, probability, risk_level, batch_id)
    VALUES (?, ?, ?, ?, ?)
    """, rows)
    
    conn.commit()
    conn.close()
    return batch_id

def get_latest_predictions(limit=100):
    """
    Fetches the most recent predictions from the database.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT customer_id, prediction, probability, risk_level, created_at, batch_id
    FROM predictions
    ORDER BY id DESC
    LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    predictions = []
    for row in rows:
        predictions.append({
            "customer_id": row[0],
            "prediction": row[1],
            "probability": row[2],
            "risk_level": row[3],
            "created_at": row[4],
            "batch_id": row[5]
        })
    return predictions

def get_prediction_stats():
    """
    Returns prediction summary statistics.
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    # Count totals
    cursor.execute("SELECT COUNT(*) FROM predictions")
    total = cursor.fetchone()[0]
    
    if total == 0:
        conn.close()
        return {"total": 0, "high": 0, "medium": 0, "low": 0, "churn_rate": 0.0}
        
    # Count by risk level
    cursor.execute("""
    SELECT risk_level, COUNT(*)
    FROM predictions
    GROUP BY risk_level
    """)
    risk_counts = dict(cursor.fetchall())
    
    # Count actual churn predictions (prediction = 1)
    cursor.execute("SELECT COUNT(*) FROM predictions WHERE prediction = 1")
    churns = cursor.fetchone()[0]
    
    conn.close()
    
    # Normalize risk keys (High, Medium, Low)
    return {
        "total": total,
        "high": risk_counts.get("High", 0) + risk_counts.get("high", 0),
        "medium": risk_counts.get("Medium", 0) + risk_counts.get("medium", 0),
        "low": risk_counts.get("Low", 0) + risk_counts.get("low", 0),
        "churn_rate": round((churns / total) * 100, 2) if total > 0 else 0.0
    }
