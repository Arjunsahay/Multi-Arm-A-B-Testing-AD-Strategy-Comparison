# src/utils.py
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest

def bootstrap_ci(data, n_bootstrap=1000, alpha=0.05):
    """
    Vectorized bootstrap confidence interval for the mean of data.
    
    Parameters:
        data (array-like): Numeric array (binary or continuous)
        n_bootstrap (int): Number of bootstrap samples
        alpha (float): Significance level
    
    Returns:
        (lower, upper) CI bounds
    """
    data = np.array(data)
    n = len(data)
    boot_idx = np.random.randint(0, n, size=(n_bootstrap, n))
    boot_samples = data[boot_idx]
    boot_means = boot_samples.mean(axis=1)
    lower = np.percentile(boot_means, 100 * alpha / 2)
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return lower, upper


def multi_arm_summary(
    df,
    target_col='converted',
    variant_col='test_group',
    control_variant=None,
    n_bootstrap=1000,
    alpha=0.05
):
    """
    Multi-arm AB summary with:
        - Conversion rate per variant
        - Bootstrap CI for conversion
        - Lift % vs control with CI
        - Z-test vs control

    Parameters:
        df (pd.DataFrame): Input dataset
        target_col (str): Binary target column
        variant_col (str): Treatment/variant column
        control_variant (str): Specify control variant (default first variant)
        n_bootstrap (int): Number of bootstrap samples
        alpha (float): Confidence level
    
    Returns:
        pd.DataFrame summary per variant
    """
    variants = df[variant_col].unique()
    control_variant = variants[0] if control_variant is None else control_variant
    control_data = df[df[variant_col]==control_variant][target_col].values
    control_mean = control_data.mean()
    
    summary = []

    for v in variants:
        data_v = df[df[variant_col]==v][target_col].values
        mean_v = data_v.mean()

        # 1️⃣ Bootstrap CI for conversion
        ci_lower, ci_upper = bootstrap_ci(data_v, n_bootstrap, alpha)

        # 2️⃣ Lift vs control
        lift = (mean_v - control_mean) / control_mean * 100 if control_mean != 0 else 0

        # 3️⃣ Bootstrap CI for lift
        n_v = len(data_v)
        boot_v_idx = np.random.randint(0, n_v, size=(n_bootstrap, n_v))
        boot_c_idx = np.random.randint(0, len(control_data), size=(n_bootstrap, len(control_data)))
        boot_v = data_v[boot_v_idx].mean(axis=1)
        boot_c = control_data[boot_c_idx].mean(axis=1)
        boot_lift = (boot_v - boot_c) / (control_mean if control_mean != 0 else 1) * 100
        lift_ci_lower = np.percentile(boot_lift, 100 * alpha / 2)
        lift_ci_upper = np.percentile(boot_lift, 100 * (1 - alpha / 2))

        # 4️⃣ Z-test vs control (skip if same as control or degenerate data)
        if v == control_variant or len(np.unique(data_v)) == 1 or len(np.unique(control_data)) == 1:
            z_stat, p_value = np.nan, np.nan
        else:
            count = np.array([data_v.sum(), control_data.sum()])
            nobs = np.array([len(data_v), len(control_data)])
            z_stat, p_value = proportions_ztest(count, nobs)

        summary.append({
            'variant': v,
            'conversion_rate': mean_v,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'lift_percent': lift,
            'lift_ci_lower': lift_ci_lower,
            'lift_ci_upper': lift_ci_upper,
            'z_stat': z_stat,
            'p_value': p_value
        })

    return pd.DataFrame(summary).sort_values('variant').reset_index(drop=True)
