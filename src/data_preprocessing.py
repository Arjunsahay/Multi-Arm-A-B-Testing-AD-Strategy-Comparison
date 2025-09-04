import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(file_path: str) -> pd.DataFrame:
    """
    Load CSV, clean, handle missing/outliers, encode variants, create features.
    """
    # Load dataset
    df = pd.read_csv(file_path)
    
    # Clean column names
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    # Handle missing values in key columns
    df = df.dropna(subset=['test_group', 'converted', 'total_ads', 'most_ads_hour'])
    
    # Encode variant dynamically
    df['variant_name'] = pd.Categorical(df['test_group']).codes
    
    # Ensure binary conversion
    df['converted'] = df['converted'].astype(int)
    
    # Feature engineering
    df['ads_hour_interaction'] = df['total_ads'] * df['most_ads_hour']
    
    # Normalization using StandardScaler
    scaler = StandardScaler()
    df[['total_ads_norm', 'most_ads_hour_norm']] = scaler.fit_transform(
        df[['total_ads', 'most_ads_hour']]
    )
    
    return df
