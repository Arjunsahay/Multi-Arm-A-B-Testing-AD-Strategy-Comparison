import matplotlib.pyplot as plt
import seaborn as sns

def plot_conversion_rate(summary_df):
    """
    Plots conversion rates, lift %, and CI for multiple variants.
    """
    sns.set(style='whitegrid', font_scale=1.2)
    plt.figure(figsize=(10,6))
    
    bars = sns.barplot(
        x='variant',
        y='conversion_rate',
        data=summary_df,
        palette='Set2',
        ci=None
    )
    
    # Add CI and lift annotations
    for i, row in summary_df.iterrows():
        bars.text(
            i, row['conversion_rate'] + 0.01,
            f"{row['conversion_rate']*100:.1f}%\nLift: {row['lift_percent']:.1f}%",
            ha='center', va='bottom', fontweight='bold'
        )
        # Add error bars manually
        plt.plot([i,i],[row['ci_lower'], row['ci_upper']], color='black', lw=2)
    
    plt.title('Conversion Rate by Variant', fontsize=16, fontweight='bold')
    plt.ylabel('Conversion Rate')
    plt.xlabel('Variant')
    plt.ylim(0, summary_df['ci_upper'].max() + 0.05)
    plt.tight_layout()
    plt.show()
