# src/analysis.py
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from src.utils import bootstrap_ci, multi_arm_summary  # import from utils

def perform_analysis(df, features=['total_ads_norm','most_ads_hour_norm','ads_hour_interaction'], target='converted'):
    """
    Full AB analysis:
    - VIF for multicollinearity
    - Logistic regression with odds ratios
    - Multi-arm AB summary with bootstrap CI, lift, z-tests
    """
    # -----------------------------
    # 1️⃣ VIF for multicollinearity
    # -----------------------------
    X = sm.add_constant(df[features])
    vif_df = pd.DataFrame({
        'feature': X.columns,
        'VIF': [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    })

    # -----------------------------
    # 2️⃣ Logistic Regression
    # -----------------------------
    y = df[target]
    logit_model = sm.Logit(y, X).fit(disp=False)
    logit_summary = logit_model.summary()

    # Odds ratios with 95% CI
    conf = logit_model.conf_int()
    odds_ratios = pd.DataFrame({
        'feature': logit_model.params.index,
        'odds_ratio': np.exp(logit_model.params.values),
        'ci_lower': np.exp(conf[0].values),
        'ci_upper': np.exp(conf[1].values)
    })

    # -----------------------------
    # 3️⃣ Multi-arm AB variant summary
    # -----------------------------
    variant_summary = multi_arm_summary(df, target_col=target, variant_col='variant_name')

    # -----------------------------
    # 4️⃣ Return results
    # -----------------------------
    return {
        'VIF': vif_df,
        'logit_summary': logit_summary,
        'odds_ratios': odds_ratios,
        'variant_summary': variant_summary
    }
