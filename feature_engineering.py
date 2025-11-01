"""Feature engineering and scaling."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def engineer_features(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Feature 1: amount_log - log transform for skew reduction (shift to handle zeros/negatives)
    # Rationale: Many ML algorithms perform better with near-normal predictors; amount is right-skewed.
    df['amount_shift'] = df['amount_capped'] - df['amount_capped'].min() + 1.0
    df['amount_log'] = np.log(df['amount_shift'])

    # Feature 2: customer recency (days since last transaction for that customer) - temporal feature
    # Rationale: Recent customers may behave differently; this helps capture recency effect.
    df = df.sort_values(['customer_id','transaction_date'])
    df['prev_tx_date'] = df.groupby('customer_id')['transaction_date'].shift(1)
    df['recency_days'] = (df['transaction_date'] - df['prev_tx_date']).dt.days.fillna(-1).astype(int)
    # For first transaction, recency_days = -1 denotes 'no previous transaction' (could be encoded later)

    # Feature 3: rolling average amount per customer (past 3 transactions)
    df['rolling_mean_3'] = df.groupby('customer_id')['amount_capped'].rolling(window=3, min_periods=1).mean().reset_index(level=0, drop=True)

    # Encode categorical variables with simple mappings (for pipeline readiness)
    # merchant_category, channel, device_type -> use pandas' category codes (documented simple approach)
    cat_cols = ['merchant_category','channel','device_type']
    for c in cat_cols:
        df[c] = df[c].astype('category')
        df[f'{c}_code'] = df[c].cat.codes  # -1 indicates NaN previously; but we filled device_type earlier

    # Scaling: choose StandardScaler for algorithm-ready numeric features (preserves outliers' central tendency)
    numeric_for_scaling = ['amount_capped','amount_log','recency_days','rolling_mean_3']
    scaler = StandardScaler()
    # Before scaling, simple check: no NaNs expected in these columns (recency_days may have -1)
    scaled = scaler.fit_transform(df[numeric_for_scaling].fillna(0))
    scaled_df = pd.DataFrame(scaled, columns=[f'{c}_std' for c in numeric_for_scaling], index=df.index)
    df = pd.concat([df, scaled_df], axis=1)

    # Also demonstrate MinMaxScaler for amount (range-sensitive use-case)
    mm = MinMaxScaler()
    df['amount_mm'] = mm.fit_transform(df[['amount_capped']])

    # Save feature list summary
    feature_summary = {
        'engineered_features': ['amount_log','recency_days','rolling_mean_3','*_code','*_std','amount_mm'],
        'notes': 'amount_log to reduce skew; recency_days and rolling_mean_3 to capture customer temporal behavior'
    }
    import json
    with open(output_dir / 'feature_summary.json', 'w') as f:
        json.dump(feature_summary, f, indent=2)

    return df
