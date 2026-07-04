import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import argparse

# Try to import config, fallback to manual paths if run outside server folder structure
try:
    import config
    DATA_PATH = config.DATA_PATH
except ImportError:
    DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'telecom_churn_data.csv'))

def generate_random_logs(num_users=10, num_events=1000, start_date='2014-06-01', end_date='2014-09-30'):
    """
    Generates realistic telecom event logs for a set of users over a timeframe.
    """
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date, '%Y-%m-%d')
    delta_days = (end_dt - start_dt).days

    # Load some existing mobile numbers as templates if CSV exists
    existing_msisdns = []
    if os.path.exists(DATA_PATH):
        try:
            # Load only a sample to avoid memory overhead
            sample_df = pd.read_csv(DATA_PATH, usecols=['mobile_number'], nrows=1000)
            existing_msisdns = sample_df['mobile_number'].astype(str).tolist()
        except Exception:
            pass

    # Select users
    msisdns = []
    user_profiles = {}
    
    # 50% existing, 50% new (or all new if no existing ones)
    for i in range(num_users):
        if existing_msisdns and random.random() < 0.5:
            msisdn = random.choice(existing_msisdns)
            # Remove to keep unique
            existing_msisdns.remove(msisdn)
        else:
            # Generate new MSISDN
            msisdn = f"99{random.randint(10000000, 99999999)}"
        
        msisdns.append(msisdn)
        
        # Assign a behavioral profile: 'loyal', 'churner', 'data_heavy', 'voice_heavy'
        profile = random.choice(['loyal', 'churner', 'data_heavy', 'voice_heavy'])
        user_profiles[msisdn] = profile

    logs = []
    
    # Emit JOIN event for new users at the start of the timeframe
    for msisdn in msisdns:
        # Generate random join date in June
        join_days_offset = random.randint(0, 15)
        join_dt = start_dt + timedelta(days=join_days_offset, hours=random.randint(0, 23))
        aon = random.randint(30, 2000)
        circle_id = random.choice([109]) # standard circle_id in the dataset
        
        log_line = f"TIMESTAMP: {join_dt.strftime('%Y-%m-%d %H:%M:%S')} | MSISDN: {msisdn} | EVENT: JOIN | AON: {aon} | CIRCLE_ID: {circle_id}"
        logs.append((join_dt, log_line))

    # Generate events
    for _ in range(num_events):
        msisdn = random.choice(msisdns)
        profile = user_profiles[msisdn]
        
        # Pick a random timestamp
        random_sec = random.randint(0, delta_days * 24 * 3600)
        event_dt = start_dt + timedelta(seconds=random_sec)
        month = event_dt.month # 6, 7, 8, 9
        
        # Apply profile-specific filters/probability shifts
        if profile == 'churner':
            # Churner has high usage in month 6 and 7, dropping in month 8, and close to zero in month 9
            if month == 8:
                if random.random() > 0.4:
                    continue # Skip 60% of events in month 8
            elif month == 9:
                if random.random() > 0.05:
                    continue # Skip 95% of events in month 9
        
        # Determine event type based on profile
        event_choices = ['RECHARGE', 'CALL', 'DATA_USAGE', 'SUBSCRIBE']
        if profile == 'data_heavy':
            event_weights = [0.2, 0.1, 0.6, 0.1]
        elif profile == 'voice_heavy':
            event_weights = [0.2, 0.7, 0.05, 0.05]
        else: # loyal or churner standard distributions
            event_weights = [0.2, 0.5, 0.2, 0.1]
            
        event = random.choices(event_choices, weights=event_weights, k=1)[0]
        log_line = ""
        
        if event == 'RECHARGE':
            # Generate amount
            amount = random.choices([10, 30, 50, 100, 200, 500, 1000], weights=[0.1, 0.2, 0.2, 0.2, 0.15, 0.1, 0.05], k=1)[0]
            is_data = random.choices(['TRUE', 'FALSE'], weights=[0.3, 0.7], k=1)[0]
            tech = random.choice(['2G', '3G']) if is_data == 'TRUE' else '2G'
            
            # Reduce recharge amount for churners in later months
            if profile == 'churner' and month == 8:
                amount = max(10, amount // 3)
            
            log_line = f"TIMESTAMP: {event_dt.strftime('%Y-%m-%d %H:%M:%S')} | MSISDN: {msisdn} | EVENT: RECHARGE | AMOUNT: {amount} | DATA: {is_data} | TECH: {tech}"
            
        elif event == 'CALL':
            direction = random.choice(['INCOMING', 'OUTGOING'])
            call_type = random.choices(['LOCAL', 'STD', 'ISD', 'SPECIAL', 'ROAMING'], weights=[0.7, 0.2, 0.02, 0.03, 0.05], k=1)[0]
            dest = random.choices(['T2T', 'T2M', 'T2F', 'T2O', 'OTHERS'], weights=[0.4, 0.5, 0.05, 0.02, 0.03], k=1)[0]
            
            # Duration in minutes
            duration = round(random.uniform(0.1, 15.0) if profile != 'voice_heavy' else random.uniform(2.0, 45.0), 2)
            
            log_line = f"TIMESTAMP: {event_dt.strftime('%Y-%m-%d %H:%M:%S')} | MSISDN: {msisdn} | EVENT: CALL | DIRECTION: {direction} | TYPE: {call_type} | DEST: {dest} | DURATION: {duration}"
            
        elif event == 'DATA_USAGE':
            tech = random.choice(['2G', '3G'])
            # Volume in MB
            vol_multiplier = 10.0 if profile == 'data_heavy' else 1.0
            volume_mb = round(random.uniform(0.5, 150.0) * vol_multiplier, 2)
            
            # Volume based cost flag (5% chance of costing additional cash VBC)
            cost = 0.0
            if random.random() < 0.05:
                cost = round(volume_mb * 0.05, 2)
                
            log_line = f"TIMESTAMP: {event_dt.strftime('%Y-%m-%d %H:%M:%S')} | MSISDN: {msisdn} | EVENT: DATA_USAGE | VOLUME_MB: {volume_mb} | TECH: {tech} | COST: {cost}"
            
        elif event == 'SUBSCRIBE':
            pack_type = random.choice(['NIGHT', 'FB', 'MONTHLY_2G', 'SACHET_2G', 'MONTHLY_3G', 'SACHET_3G'])
            log_line = f"TIMESTAMP: {event_dt.strftime('%Y-%m-%d %H:%M:%S')} | MSISDN: {msisdn} | EVENT: SUBSCRIBE | PACK_TYPE: {pack_type}"
            
        if log_line:
            logs.append((event_dt, log_line))

    # Sort logs by timestamp
    logs.sort(key=lambda x: x[0])
    
    return [line for _, line in logs]

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate random telecom logs.")
    parser.add_argument('--users', type=int, default=10, help="Number of users to generate logs for")
    parser.add_argument('--events', type=int, default=1000, help="Number of events to generate")
    parser.add_argument('--output', type=str, default='simulated_telecom.log', help="Output file path")
    args = parser.parse_args()

    print(f"Generating {args.events} events for {args.users} users...")
    log_lines = generate_random_logs(num_users=args.users, num_events=args.events)
    
    with open(args.output, 'w') as f:
        for line in log_lines:
            f.write(line + '\n')
            
    print(f"Logs written to {args.output}")
