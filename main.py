"""Entry point for Week 1 assignment pipeline.
This script generates a synthetic customer-transaction dataset, performs EDA, data cleaning,
feature engineering, scaling, and writes outputs to the outputs/ folder.

Synthetic dataset parameters:
- n_rows = 5000
- start_date: 2024-01-01, end_date: 2025-09-30
- categories: ['grocery','electronics','travel','entertainment','utilities','health']
- channels: ['online','in-store','mobile']
- introduces ~5% missingness in 'device_type' and random NaNs in 'amount'
- injects extreme outliers into 'amount' for 0.5% of rows
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
from eda import run_eda
from cleaning import clean_data
from feature_engineering import engineer_features

RANDOM_SEED = 42

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / 'data'
OUTPUT_DIR = BASE / 'outputs'
SRC_DIR = BASE / 'src'
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

def generate_synthetic_transactions(n_rows=5000, seed=RANDOM_SEED):
    np.random.seed(seed)
    import uuid, random
    start = datetime(2024,1,1)
    end = datetime(2025,9,30)
    days = (end - start).days
    customer_pool = [f"C{str(i).zfill(5)}" for i in range(1,1501)]  # 1500 customers
    categories = ['grocery','electronics','travel','entertainment','utilities','health']
    channels = ['online','in-store','mobile']
    device_types = ['desktop','mobile','tablet','other']

    rows = []
    for i in range(n_rows):
        transaction_id = str(uuid.uuid4())
        customer_id = np.random.choice(customer_pool)
        # random date in range
        tx_date = start + pd.Timedelta(days=int(np.random.rand()*days))
        # amount skewed positively
        amount = np.round(np.random.exponential(scale=70.0) + 5,2)
        # inject some zero/negative occasional amounts to simulate refunds or bad data
        if np.random.rand() < 0.01:
            amount = -abs(np.round(np.random.exponential(scale=30.0),2))
        # inject extreme outliers
        if np.random.rand() < 0.005:
            amount = amount * 50 + 1000
        merchant_category = np.random.choice(categories, p=[0.30,0.15,0.10,0.10,0.25,0.10])
        channel = np.random.choice(channels, p=[0.5,0.3,0.2])
        device = np.random.choice(device_types, p=[0.5,0.4,0.08,0.02])
        is_fraud = 1 if (amount>2000 and np.random.rand()<0.4) else 0
        rows.append({
            'transaction_id': transaction_id,
            'customer_id': customer_id,
            'transaction_date': tx_date.strftime('%Y-%m-%d'),
            'amount': amount,
            'merchant_category': merchant_category,
            'channel': channel,
            'device_type': device,
            'is_fraud': is_fraud
        })
    df = pd.DataFrame(rows)
    # Introduce missingness
    df.loc[df.sample(frac=0.05, random_state=seed).index, 'device_type'] = pd.NA
    # Introduce random NaNs in amount (~1%)
    df.loc[df.sample(frac=0.01, random_state=seed+1).index, 'amount'] = pd.NA
    return df

def main():
    print('Generating dataset...')
    df = generate_synthetic_transactions()
    csv_path = DATA_DIR / 'synthetic_transactions.csv'
    df.to_csv(csv_path, index=False)
    print(f'Dataset written to: {csv_path} (rows={len(df)})')

    print('Running EDA...')
    run_eda(df, OUTPUT_DIR)

    print('Cleaning data...')
    clean_df = clean_data(df.copy(), OUTPUT_DIR)
    print('Feature engineering...')
    feat_df = engineer_features(clean_df.copy(), OUTPUT_DIR)

    # final save
    final_csv = OUTPUT_DIR / 'final_featured_scaled.csv'
    feat_df.to_csv(final_csv, index=False)
    print(f'Final dataset with features saved to {final_csv}')

if __name__ == '__main__':
    main()
