import pytest
import numpy as np
import pandas as pd
from src.analysis import perform_analysis

def test_perform_analysis_basic():
    np.random.seed(42)
    df = pd.DataFrame({
        'total_ads_norm': np.random.randn(100),
        'most_ads_hour_norm': np.random.randn(100),
        'ads_hour_interaction': np.random.randn(100),
        'converted': np.random.choice([0,1],100),
        'variant_name': np.random.choice([0,1,2],100)  # Multi-arm
    })
    
    results = perform_analysis(df)
    
    # Check expected keys
    assert 'logit_summary' in results
    assert 'VIF' in results
    assert 'odds_ratios' in results
    assert 'variant_summary' in results
    
    # Variant summary checks
    vs = results['variant_summary']
    assert all(col in vs.columns for col in ['variant','conversion_rate','ci_lower','ci_upper','lift_percent','z_stat','p_value'])
    assert vs['conversion_rate'].between(0,1).all()

def test_single_variant_edge_case():
    df = pd.DataFrame({
        'total_ads_norm': [0.1, -0.2],
        'most_ads_hour_norm': [0.3, -0.3],
        'ads_hour_interaction': [0.03, -0.06],
        'converted': [1,0],
        'variant_name': [0,0]
    })
    
    results = perform_analysis(df)
    vs = results['variant_summary']
    # Lift should be 0 and z_stat/p_value should be nan
    assert (vs['lift_percent'] == 0).all()
    assert vs['z_stat'].isna().all()
    assert vs['p_value'].isna().all()
