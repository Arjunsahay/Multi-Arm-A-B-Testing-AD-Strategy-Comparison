import pytest
import pandas as pd
from src.data_preprocessing import load_and_preprocess

def test_load_and_preprocess(tmp_path):
    # Create sample CSV
    file = tmp_path / "test.csv"
    df = pd.DataFrame({
        'user_id':[1,2,3],
        'test_group':['control','treatment','ad'],
        'converted':[0,1,1],
        'total_ads':[5,10,8],
        'most_ads_hour':[12,18,15]
    })
    df.to_csv(file, index=False)
    
    df_processed = load_and_preprocess(file)
    
    # Checks
    assert 'variant_name' in df_processed.columns
    assert 'ads_hour_interaction' in df_processed.columns
    assert 'total_ads_norm' in df_processed.columns
    assert 'most_ads_hour_norm' in df_processed.columns
    assert df_processed['converted'].dtype == int
    assert df_processed.shape[0] == 3

def test_missing_values(tmp_path):
    file = tmp_path / "test_missing.csv"
    df = pd.DataFrame({
        'user_id':[1,2],
        'test_group':['control', None],
        'converted':[1,1],
        'total_ads':[5, None],
        'most_ads_hour':[12,18]
    })
    df.to_csv(file, index=False)
    
    df_processed = load_and_preprocess(file)
    # Only row with complete data remains
    assert df_processed.shape[0] == 1
