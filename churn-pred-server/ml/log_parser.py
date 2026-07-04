import os
import re
import pandas as pd
import numpy as np
from datetime import datetime

# Try to import config, fallback to manual paths if run outside server folder structure
try:
    import config
    DATA_PATH = config.DATA_PATH
except ImportError:
    DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'telecom_churn_data.csv'))

def parse_log_line(line):
    """
    Parses a single text log line of format:
    TIMESTAMP: YYYY-MM-DD HH:MM:SS | MSISDN: <phone> | EVENT: <type> | key1: val1 | key2: val2 ...
    """
    line = line.strip()
    if not line:
        return None
        
    parts = [part.strip() for part in line.split('|')]
    payload = {}
    for part in parts:
        if ':' not in part:
            continue
        key, val = part.split(':', 1)
        payload[key.strip().upper()] = val.strip()
        
    return payload

def safe_add(df, idx, col, val):
    """
    Safely adds a value to a column, handling missing columns and NaN values.
    """
    if col in df.columns:
        df.loc[idx, col] = df.loc[idx, col].fillna(0.0) + val

def init_new_user_row(df, msisdn, circle_id=109, aon=365):
    """
    Creates a dictionary representing a new customer row with default values.
    """
    new_row = {}
    # Determine type of mobile number in df
    if len(df) > 0:
        sample_val = df['mobile_number'].iloc[0]
        if isinstance(sample_val, (int, np.integer)):
            msisdn_val = int(msisdn)
        elif isinstance(sample_val, (float, np.floating)):
            msisdn_val = float(msisdn)
        else:
            msisdn_val = str(msisdn)
    else:
        msisdn_val = int(msisdn)

    for col in df.columns:
        if col == 'mobile_number':
            new_row[col] = msisdn_val
        elif col == 'circle_id':
            new_row[col] = circle_id
        elif col == 'aon':
            new_row[col] = aon
        elif 'date' in col:
            new_row[col] = np.nan
        else:
            new_row[col] = 0.0
            
    return new_row

def update_dataframe_with_logs(df, logs):
    """
    Parses a list of log payloads and updates the pandas DataFrame.
    """
    df = df.copy()
    
    # Pre-parse timestamps and sort logs chronologically
    valid_logs = []
    for log in logs:
        if not log or 'TIMESTAMP' not in log or 'MSISDN' not in log or 'EVENT' not in log:
            continue
        try:
            ts_str = log['TIMESTAMP']
            # support YYYY-MM-DD HH:MM:SS or just YYYY-MM-DD
            if len(ts_str) > 10:
                dt = datetime.strptime(ts_str, '%Y-%m-%d %H:%M:%S')
            else:
                dt = datetime.strptime(ts_str, '%Y-%m-%d')
            valid_logs.append((dt, log))
        except Exception as e:
            print(f"Skipping log due to timestamp error: {ts_str}. Error: {e}")
            
    valid_logs.sort(key=lambda x: x[0])
    
    for dt, payload in valid_logs:
        msisdn = payload['MSISDN']
        event = payload['EVENT'].upper()
        M = str(dt.month) # e.g. '6', '7', '8', '9'
        
        # Locate user row
        # Check if mobile_number matches string or integer format
        try:
            msisdn_int = int(msisdn)
            idx = df.index[df['mobile_number'] == msisdn_int]
            if len(idx) == 0:
                idx = df.index[df['mobile_number'] == msisdn]
        except ValueError:
            idx = df.index[df['mobile_number'] == msisdn]
            
        if len(idx) == 0:
            # Create a new user row
            aon = int(payload.get('AON', 365))
            circle_id = int(payload.get('CIRCLE_ID', 109))
            new_row = init_new_user_row(df, msisdn, circle_id, aon)
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            # Re-locate index of the newly added row
            idx = [df.index[-1]]
            
        # Perform updates based on EVENT type
        if event == 'JOIN':
            # Set Age on Network and circle_id
            if 'AON' in payload:
                df.loc[idx, 'aon'] = float(payload['AON'])
            if 'CIRCLE_ID' in payload:
                df.loc[idx, 'circle_id'] = float(payload['CIRCLE_ID'])
                
        elif event == 'SET':
            # Custom column override
            col = payload.get('COLUMN', '')
            val = payload.get('VALUE', '')
            if col in df.columns:
                try:
                    # Check column datatype to cast value
                    col_type = df[col].dtype
                    if np.issubdtype(col_type, np.integer):
                        df.loc[idx, col] = int(float(val))
                    elif np.issubdtype(col_type, np.floating):
                        df.loc[idx, col] = float(val)
                    else:
                        df.loc[idx, col] = str(val)
                except Exception as e:
                    print(f"Failed to set column {col} to value {val}: {e}")
                    
        elif event == 'RECHARGE':
            amount = float(payload.get('AMOUNT', 0.0))
            is_data = payload.get('DATA', 'FALSE').upper() == 'TRUE'
            tech = payload.get('TECH', '2G').upper()
            
            safe_add(df, idx, f'total_rech_num_{M}', 1.0)
            safe_add(df, idx, f'total_rech_amt_{M}', amount)
            safe_add(df, idx, f'arpu_{M}', amount)
            
            max_col = f'max_rech_amt_{M}'
            if max_col in df.columns:
                current_max = df.loc[idx, max_col].fillna(0.0).max()
                df.loc[idx, max_col] = max(current_max, amount)
                
            date_str = f"{dt.month}/{dt.day}/{dt.year}"
            date_col = f'date_of_last_rech_{M}'
            if date_col in df.columns:
                df.loc[idx, date_col] = date_str
                
            last_day_col = f'last_day_rch_amt_{M}'
            if last_day_col in df.columns:
                df.loc[idx, last_day_col] = amount
                
            if is_data:
                safe_add(df, idx, f'total_rech_data_{M}', 1.0)
                
                max_data_col = f'max_rech_data_{M}'
                if max_data_col in df.columns:
                    current_max_data = df.loc[idx, max_data_col].fillna(0.0).max()
                    df.loc[idx, max_data_col] = max(current_max_data, amount)
                    
                avg_data_col = f'av_rech_amt_data_{M}'
                if avg_data_col in df.columns:
                    count = df.loc[idx, f'total_rech_data_{M}'].max()
                    old_avg = df.loc[idx, avg_data_col].fillna(0.0).max()
                    if count > 0:
                        df.loc[idx, avg_data_col] = (old_avg * (count - 1) + amount) / count
                        
                date_data_col = f'date_of_last_rech_data_{M}'
                if date_data_col in df.columns:
                    df.loc[idx, date_data_col] = date_str
                    
                if tech == '3G':
                    safe_add(df, idx, f'count_rech_3g_{M}', 1.0)
                elif tech == '2G':
                    safe_add(df, idx, f'count_rech_2g_{M}', 1.0)
                    
        elif event == 'CALL':
            duration = float(payload.get('DURATION', 0.0))
            direction = payload.get('DIRECTION', '').upper()
            call_type = payload.get('TYPE', '').upper()
            dest = payload.get('DEST', '').upper()
            
            if direction == 'OUTGOING':
                safe_add(df, idx, f'total_og_mou_{M}', duration)
                
                if dest == 'T2T':
                    safe_add(df, idx, f'onnet_mou_{M}', duration)
                    if call_type == 'LOCAL':
                        safe_add(df, idx, f'loc_og_t2t_mou_{M}', duration)
                        safe_add(df, idx, f'loc_og_mou_{M}', duration)
                    elif call_type == 'STD':
                        safe_add(df, idx, f'std_og_t2t_mou_{M}', duration)
                        safe_add(df, idx, f'std_og_mou_{M}', duration)
                        
                elif dest == 'T2M':
                    safe_add(df, idx, f'offnet_mou_{M}', duration)
                    if call_type == 'LOCAL':
                        safe_add(df, idx, f'loc_og_t2m_mou_{M}', duration)
                        safe_add(df, idx, f'loc_og_mou_{M}', duration)
                    elif call_type == 'STD':
                        safe_add(df, idx, f'std_og_t2m_mou_{M}', duration)
                        safe_add(df, idx, f'std_og_mou_{M}', duration)
                        
                elif dest == 'T2F':
                    if call_type == 'LOCAL':
                        safe_add(df, idx, f'loc_og_t2f_mou_{M}', duration)
                        safe_add(df, idx, f'loc_og_mou_{M}', duration)
                    elif call_type == 'STD':
                        safe_add(df, idx, f'std_og_t2f_mou_{M}', duration)
                        safe_add(df, idx, f'std_og_mou_{M}', duration)
                        
                elif dest == 'T2C':
                    if call_type == 'LOCAL':
                        safe_add(df, idx, f'loc_og_t2c_mou_{M}', duration)
                        
                if call_type == 'ISD':
                    safe_add(df, idx, f'isd_og_mou_{M}', duration)
                elif call_type == 'SPECIAL':
                    safe_add(df, idx, f'spl_og_mou_{M}', duration)
                elif dest == 'OTHERS':
                    safe_add(df, idx, f'og_others_{M}', duration)
                elif call_type == 'ROAMING':
                    safe_add(df, idx, f'roam_og_mou_{M}', duration)
                    
            elif direction == 'INCOMING':
                safe_add(df, idx, f'total_ic_mou_{M}', duration)
                
                if dest == 'T2T':
                    if call_type == 'LOCAL':
                        safe_add(df, idx, f'loc_ic_t2t_mou_{M}', duration)
                        safe_add(df, idx, f'loc_ic_mou_{M}', duration)
                    elif call_type == 'STD':
                        safe_add(df, idx, f'std_ic_t2t_mou_{M}', duration)
                        safe_add(df, idx, f'std_ic_mou_{M}', duration)
                        
                elif dest == 'T2M':
                    if call_type == 'LOCAL':
                        safe_add(df, idx, f'loc_ic_t2m_mou_{M}', duration)
                        safe_add(df, idx, f'loc_ic_mou_{M}', duration)
                    elif call_type == 'STD':
                        safe_add(df, idx, f'std_ic_t2m_mou_{M}', duration)
                        safe_add(df, idx, f'std_ic_mou_{M}', duration)
                        
                elif dest == 'T2F':
                    if call_type == 'LOCAL':
                        safe_add(df, idx, f'loc_ic_t2f_mou_{M}', duration)
                        safe_add(df, idx, f'loc_ic_mou_{M}', duration)
                    elif call_type == 'STD':
                        safe_add(df, idx, f'std_ic_t2f_mou_{M}', duration)
                        safe_add(df, idx, f'std_ic_mou_{M}', duration)
                        
                elif dest == 'T2O':
                    if call_type == 'STD':
                        safe_add(df, idx, f'std_ic_t2o_mou_{M}', duration)
                        safe_add(df, idx, f'std_ic_mou_{M}', duration)
                        
                if call_type == 'ISD':
                    safe_add(df, idx, f'isd_ic_mou_{M}', duration)
                elif call_type == 'SPECIAL':
                    safe_add(df, idx, f'spl_ic_mou_{M}', duration)
                elif dest == 'OTHERS':
                    safe_add(df, idx, f'ic_others_{M}', duration)
                elif call_type == 'ROAMING':
                    safe_add(df, idx, f'roam_ic_mou_{M}', duration)
                    
        elif event == 'DATA_USAGE':
            volume = float(payload.get('VOLUME_MB', 0.0))
            tech = payload.get('TECH', '2G').upper()
            cost = float(payload.get('COST', 0.0))
            
            if tech == '3G':
                safe_add(df, idx, f'vol_3g_mb_{M}', volume)
                if cost > 0:
                    month_name = {6: 'jun', 7: 'jul', 8: 'aug', 9: 'sep'}.get(dt.month, '')
                    if month_name:
                        safe_add(df, idx, f'{month_name}_vbc_3g', cost)
            elif tech == '2G':
                safe_add(df, idx, f'vol_2g_mb_{M}', volume)
                
        elif event == 'SUBSCRIBE':
            pack_type = payload.get('PACK_TYPE', '').upper()
            if pack_type == 'NIGHT':
                df.loc[idx, f'night_pck_user_{M}'] = 1.0
            elif pack_type == 'FB':
                df.loc[idx, f'fb_user_{M}'] = 1.0
            elif pack_type == 'MONTHLY_2G':
                safe_add(df, idx, f'monthly_2g_{M}', 1.0)
            elif pack_type == 'SACHET_2G':
                safe_add(df, idx, f'sachet_2g_{M}', 1.0)
            elif pack_type == 'MONTHLY_3G':
                safe_add(df, idx, f'monthly_3g_{M}', 1.0)
            elif pack_type == 'SACHET_3G':
                safe_add(df, idx, f'sachet_3g_{M}', 1.0)
                
    return df

def parse_log_file(log_file_path, df_path=None):
    """
    Reads a file of log lines, applies updates to telecom_churn_data.csv (or df_path),
    and saves the file back. Returns updated list of MSISDNs.
    """
    if df_path is None:
        df_path = DATA_PATH
        
    if not os.path.exists(df_path):
        raise FileNotFoundError(f"Data source CSV not found at: {df_path}")
        
    df = pd.read_csv(df_path)
    
    logs = []
    with open(log_file_path, 'r') as f:
        for line in f:
            payload = parse_log_line(line)
            if payload:
                logs.append(payload)
                
    updated_df = update_dataframe_with_logs(df, logs)
    updated_df.to_csv(df_path, index=False)
    
    # Return unique MSISDNs that were modified/added in this run
    msisdns_modified = set()
    for log in logs:
        if 'MSISDN' in log:
            msisdns_modified.add(log['MSISDN'])
            
    return list(msisdns_modified)
