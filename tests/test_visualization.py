import pytest
import pandas as pd
from src.visualization import plot_conversion_rate

def test_plot_conversion_rate_runs():
    df = pd.DataFrame({
        'variant':[0,1,2],
        'conversion_rate':[0.1,0.15,0.2],
        'ci_lower':[0.05,0.1,0.15],
        'ci_upper':[0.15,0.2,0.25],
        'lift_percent':[0,50,100],
        'z_stat':[None,2.1,3.2],
        'p_value':[None,0.035,0.01]
    })
    # Should run without errors
    plot_conversion_rate(df)
