import pytest
import os
import sys
import pandas as pd
import numpy as np

# Add server directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml import log_parser, log_generator

def test_parse_log_line():
    """Verify log_parser can parse raw log lines into dictionaries."""
    # Test call log
    line1 = "TIMESTAMP: 2014-06-15 10:30:00 | MSISDN: 9990001234 | EVENT: CALL | DIRECTION: OUTGOING | TYPE: LOCAL | DEST: T2T | DURATION: 10.5"
    payload1 = log_parser.parse_log_line(line1)
    assert payload1 is not None
    assert payload1["EVENT"] == "CALL"
    assert payload1["MSISDN"] == "9990001234"
    assert payload1["DURATION"] == "10.5"
    assert payload1["DIRECTION"] == "OUTGOING"
    assert payload1["DEST"] == "T2T"
    assert payload1["TIMESTAMP"] == "2014-06-15 10:30:00"

    # Test recharge log
    line2 = "TIMESTAMP: 2014-07-20 14:15:00 | MSISDN: 9990005678 | EVENT: RECHARGE | AMOUNT: 250 | DATA: TRUE | TECH: 3G"
    payload2 = log_parser.parse_log_line(line2)
    assert payload2 is not None
    assert payload2["EVENT"] == "RECHARGE"
    assert payload2["AMOUNT"] == "250"
    assert payload2["DATA"] == "TRUE"
    assert payload2["TECH"] == "3G"

    # Test invalid log
    assert log_parser.parse_log_line("") is None
    assert log_parser.parse_log_line("INVALID LOG LINE WITHOUT COLONS") == {}

def test_log_generator():
    """Verify log generator output properties."""
    num_users = 3
    num_events = 50
    logs = log_generator.generate_random_logs(num_users=num_users, num_events=num_events)
    
    assert len(logs) >= num_users # should have JOIN events + random events
    
    # Check that logs contain expected keywords
    join_count = 0
    recharge_count = 0
    call_count = 0
    
    for line in logs:
        assert "TIMESTAMP:" in line
        assert "MSISDN:" in line
        assert "EVENT:" in line
        
        if "EVENT: JOIN" in line:
            join_count += 1
        elif "EVENT: RECHARGE" in line:
            recharge_count += 1
        elif "EVENT: CALL" in line:
            call_count += 1
            
    assert join_count == num_users # One JOIN event per user
    assert recharge_count + call_count > 0

def test_dataframe_updates():
    """Verify log_parser updates DataFrame columns correctly based on events."""
    # Setup mock DataFrame mimicking telecom_churn_data.csv structure
    columns = [
        'mobile_number', 'circle_id', 'aon',
        'arpu_6', 'total_rech_num_6', 'total_rech_amt_6', 'max_rech_amt_6', 'date_of_last_rech_6',
        'total_og_mou_6', 'onnet_mou_6', 'loc_og_t2t_mou_6', 'loc_og_mou_6',
        'total_ic_mou_7', 'loc_ic_t2t_mou_7', 'loc_ic_mou_7',
        'vol_3g_mb_8', 'jun_vbc_3g'
    ]
    
    data = [
        [9990001111, 109, 500, 100.0, 2, 200.0, 100.0, '6/10/2014', 50.0, 20.0, 10.0, 30.0, 40.0, 15.0, 25.0, 100.0, 5.0]
    ]
    
    df = pd.DataFrame(data, columns=columns)
    
    # 1. Test JOIN Event (Existing user - should update circle_id and aon)
    log_join = {
        'TIMESTAMP': '2014-06-01 00:00:00',
        'MSISDN': '9990001111',
        'EVENT': 'JOIN',
        'AON': '600',
        'CIRCLE_ID': '110'
    }
    df_updated = log_parser.update_dataframe_with_logs(df, [log_join])
    assert df_updated.loc[0, 'aon'] == 600
    assert df_updated.loc[0, 'circle_id'] == 110
    
    # 2. Test RECHARGE Event (Month 6)
    log_rech = {
        'TIMESTAMP': '2014-06-25 15:30:00',
        'MSISDN': '9990001111',
        'EVENT': 'RECHARGE',
        'AMOUNT': '150.0',
        'DATA': 'FALSE'
    }
    df_updated = log_parser.update_dataframe_with_logs(df_updated, [log_rech])
    assert df_updated.loc[0, 'total_rech_num_6'] == 3 # 2 + 1
    assert df_updated.loc[0, 'total_rech_amt_6'] == 350.0 # 200 + 150
    assert df_updated.loc[0, 'max_rech_amt_6'] == 150.0 # max(100, 150)
    assert df_updated.loc[0, 'arpu_6'] == 250.0 # 100 + 150
    assert df_updated.loc[0, 'date_of_last_rech_6'] == '6/25/2014'

    # 3. Test CALL Event (Month 6 Outgoing)
    log_call = {
        'TIMESTAMP': '2014-06-26 12:00:00',
        'MSISDN': '9990001111',
        'EVENT': 'CALL',
        'DIRECTION': 'OUTGOING',
        'TYPE': 'LOCAL',
        'DEST': 'T2T',
        'DURATION': '12.5'
    }
    df_updated = log_parser.update_dataframe_with_logs(df_updated, [log_call])
    assert df_updated.loc[0, 'total_og_mou_6'] == 62.5 # 50 + 12.5
    assert df_updated.loc[0, 'onnet_mou_6'] == 32.5 # 20 + 12.5
    assert df_updated.loc[0, 'loc_og_t2t_mou_6'] == 22.5 # 10 + 12.5
    assert df_updated.loc[0, 'loc_og_mou_6'] == 42.5 # 30 + 12.5

    # 4. Test SET Event (Column override)
    log_set = {
        'TIMESTAMP': '2014-06-28 00:00:00',
        'MSISDN': '9990001111',
        'EVENT': 'SET',
        'COLUMN': 'arpu_6',
        'VALUE': '500.0'
    }
    df_updated = log_parser.update_dataframe_with_logs(df_updated, [log_set])
    assert df_updated.loc[0, 'arpu_6'] == 500.0

    # 5. Test Creating a New User via logs
    log_new_user = {
        'TIMESTAMP': '2014-06-02 08:00:00',
        'MSISDN': '9998887777',
        'EVENT': 'JOIN',
        'AON': '120',
        'CIRCLE_ID': '109'
    }
    df_updated = log_parser.update_dataframe_with_logs(df_updated, [log_new_user])
    # check new row exists
    new_user_row = df_updated[df_updated['mobile_number'] == 9998887777]
    assert len(new_user_row) == 1
    assert new_user_row.iloc[0]['aon'] == 120
    assert new_user_row.iloc[0]['circle_id'] == 109
    assert new_user_row.iloc[0]['arpu_6'] == 0.0 # Default value
