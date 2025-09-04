"""
Main script to run full A/B testing analysis pipeline.
"""

from src.data_preprocessing import load_and_preprocess
from src.analysis import perform_analysis
from src.visualization import plot_conversion_rate

def main():
    # Load & preprocess data
    file_path = 'data/marketing_ab_test.csv'  # Change path if needed
    df = load_and_preprocess(file_path)
    
    print("✅ Data Preprocessing Complete")
    
    # Run analysis
    results = perform_analysis(df)
    print("✅ Statistical Analysis Complete")
    
    # Print logistic regression summary
    print("\n=== Logistic Regression Summary ===")
    print(results['logit_summary'])
    
    # Print odds ratios
    print("\n=== Odds Ratios with 95% CI ===")
    print(results['odds_ratios'])
    
    # Print variant-level summary
    print("\n=== Variant Summary ===")
    print(results['variant_summary'])
    
    # Plot conversion rates
    plot_conversion_rate(results['variant_summary'])
    print("✅ Visualization Complete")

if __name__ == "__main__":
    main()
