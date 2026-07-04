import os
import json
import pandas as pd
from ml.log_generator import generate_random_logs
from ml.log_parser import parse_log_file, update_dataframe_with_logs
from ml.predict import predict_batch
from ml.database import store_predictions
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def verify_end_to_end():
    print("--- Starting End-to-End Verification ---")
    
    # 1. Generate Dummy Data
    print("\n1. Generating dummy log data...")
    log_file_path = "test_verification.log"
    log_lines = generate_random_logs(num_users=2, num_events=10)
    with open(log_file_path, "w") as f:
        for line in log_lines:
            f.write(line + "\n")
    print(f"Logs generated at: {log_file_path}")
    
    # 2. Parse Logs and Update Dataframe
    print("\n2. Parsing logs and updating dataset...")
    # parse_log_file already updates the CSV and returns a list of modified MSISDNs
    modified_msisdns = parse_log_file(log_file_path, df_path="../data/telecom_churn_data.csv")
    print(f"Updated dataframe. Changed customers: {modified_msisdns}")
    
    # 3. Model Prediction
    print("\n3. Running model prediction on updated data...")
    # Reload df to get the updated rows
    updated_df = pd.read_csv("../data/telecom_churn_data.csv")
    customer_rows = updated_df[updated_df['mobile_number'].astype(str).isin([str(x) for x in modified_msisdns])]
    
    predictions = predict_batch(customer_rows)
    print("\n--- Prediction Results ---")
    for pred in predictions:
        print(f"Customer: {pred.get('customer_id', 'Unknown')}")
        print(f"  Churn Risk: {pred.get('risk_level', 'Unknown')} (Probability: {pred.get('probability', 0.0):.4f})")
        print(f"  Raw Prediction Data: {pred}")
        print("-" * 30)
        
    print("\n4. Verification Complete.")
    
    # Cleanup
    if os.path.exists(log_file_path):
        os.remove(log_file_path)

if __name__ == "__main__":
    verify_end_to_end()
