"""Data cleaning: missing value strategies and outlier handling."""
from pathlib import Path
import pandas as pd
import numpy as np

def clean_data(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log = []

    # Ensure correct dtypes
    df['transaction_date'] = pd.to_datetime(df['transaction_date'], errors='coerce')
    log.append(f"Parsed transaction_date, nulls={df['transaction_date'].isna().sum()}")

    # Missing values strategy:
    # - device_type: categorical -> impute with mode (assume MCAR for small fraction)
    # - amount: numeric -> impute with median (robust to skew) if missing
    # - For customer_id/transaction_id: if missing, drop (identifiers shouldn't be missing)
    if df['device_type'].isna().any():
        mode = df['device_type'].mode(dropna=True)
        if not mode.empty:
            df['device_type'] = df['device_type'].fillna(mode[0])
            log.append(f"device_type NaNs filled with mode='{mode[0]}'")

    if df['amount'].isna().any():
        median_amt = df['amount'].median(skipna=True)
        df['amount'] = df['amount'].fillna(median_amt)
        log.append(f"amount NaNs filled with median={median_amt}")

    # Outlier detection: use IQR method for amount and z-score for an additional check.
    # IQR: cap values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] (winsorize) to avoid dropping many observations.
    amt = df['amount']
    q1 = amt.quantile(0.25)
    q3 = amt.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    log.append(f"Amount IQR-based bounds: lower={lower}, upper={upper}")

    # Count outliers
    outlier_mask = (amt < lower) | (amt > upper)
    n_outliers = outlier_mask.sum()
    log.append(f"Detected {n_outliers} outliers by IQR method.")

    # Winsorize: cap to the 1st and 99th percentiles to handle extreme skew and preserve sample size.
    p1 = amt.quantile(0.01)
    p99 = amt.quantile(0.99)
    df['amount_capped'] = amt.clip(lower=p1, upper=p99)
    log.append(f"Capped 'amount' to [p1={p1}, p99={p99}] into new column 'amount_capped'.")

    # Negative amounts: treat as refunds; keep but flag
    df['is_refund'] = (df['amount_capped'] < 0).astype(int)
    log.append(f"Flagged refunds in 'is_refund'. Count={df['is_refund'].sum()}")

    # Basic validation: ensure no missing identifiers
    missing_ids = df['transaction_id'].isna().sum() + df['customer_id'].isna().sum()
    if missing_ids > 0:
        df = df.dropna(subset=['transaction_id','customer_id'])
        log.append(f"Dropped rows with missing transaction_id/customer_id: {missing_ids}")

    # Save cleaning log
    with open(output_dir / 'cleaning_log.txt', 'w') as f:
        f.write('\n'.join(log))

    # Return cleaned DF (we keep original amount and add amount_capped)
    return df
