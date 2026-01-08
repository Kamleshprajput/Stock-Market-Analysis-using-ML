import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def normalize_csv_data(input_csv, output_csv, normalization='minmax', nan_threshold=0.5, impute_method='mean'):
    """
    Normalize data from a CSV file for HMM input.
    
    Parameters:
    - input_csv: Path to input CSV file.
    - output_csv: Path to save normalized CSV file.
    - normalization: 'minmax' for Min-Max Scaling, 'standard' for Standard Scaling.
    - nan_threshold: Fraction of NaN values above which a feature is excluded (0 to 1).
    - impute_method: 'mean' to impute NaN with mean, 'zero' to use 0, None to exclude rows with NaN.
    """
    try:
        # Read CSV
        df = pd.read_csv(input_csv)
        print(f"Loaded CSV with {len(df)} rows and {len(df.columns)} columns")
        
        # Identify columns
        if 'Ticker' in df.columns:
            ticker_col = 'Ticker'
            feature_cols = [col for col in df.columns if col != ticker_col and df[col].dtype in [np.float64, np.int64]]
        else:
            ticker_col = None
            feature_cols = [col for col in df.columns if df[col].dtype in [np.float64, np.int64]]
        print(f"Feature columns: {feature_cols}")
        
        # Check for NaN values
        nan_counts = df[feature_cols].isna().sum()
        nan_fractions = nan_counts / len(df)
        print("\nNaN Statistics:")
        for col, count, frac in zip(nan_counts.index, nan_counts, nan_fractions):
            print(f"{col}: {count} NaN values ({frac:.2%})")
        
        # Exclude features with too many NaN values
        valid_features = [col for col in feature_cols if nan_fractions[col] <= nan_threshold]
        excluded_features = [col for col in feature_cols if col not in valid_features]
        if excluded_features:
            print(f"\nExcluding features with >{nan_threshold*100}% NaN: {excluded_features}")
        if not valid_features:
            raise ValueError("No valid features after NaN threshold filtering")
        
        # Handle NaN values
        if impute_method:
            if impute_method == 'mean':
                df[valid_features] = df[valid_features].fillna(df[valid_features].mean())
                print("\nImputed NaN values with feature means")
            elif impute_method == 'zero':
                df[valid_features] = df[valid_features].fillna(0)
                print("\nImputed NaN values with 0")
        else:
            initial_rows = len(df)
            df = df.dropna(subset=valid_features)
            print(f"\nDropped {initial_rows - len(df)} rows with NaN values")
            if df.empty:
                raise ValueError("No rows remain after dropping NaN values")
        
        # Normalize features
        if normalization == 'minmax':
            scaler = MinMaxScaler()
            print("\nApplying Min-Max Scaling")
        elif normalization == 'standard':
            scaler = StandardScaler()
            print("\nApplying Standard Scaling")
        else:
            raise ValueError("Normalization must be 'minmax' or 'standard'")
        
        df[valid_features] = scaler.fit_transform(df[valid_features])
        
        # Verify no NaN values remain
        if df[valid_features].isna().any().any():
            raise ValueError("NaN values remain after processing")
        
        # Prepare output DataFrame
        if ticker_col:
            output_df = df[[ticker_col] + valid_features]
        else:
            output_df = df[valid_features]
        
        # Save to CSV
        output_df.to_csv(output_csv, index=False)
        print(f"\nNormalized data saved to {output_csv}")
        print(f"Output shape: {output_df.shape}")
        
        # Display sample
        print("\nSample of normalized data:")
        print(output_df.head())
        
    except Exception as e:
        print(f"Error processing CSV: {str(e)}")

def main():
    print("CSV Data Normalizer for HMM Input")
    
    # Get user input
    input_csv = input("Enter the input CSV file path (e.g., nifty50_financials.csv): ")
    output_csv = input("Enter the output CSV file path (e.g., nifty50_normalized.csv): ")
    normalization = input("Enter normalization method (minmax/standard, default minmax): ").lower() or 'minmax'
    nan_threshold = input("Enter NaN threshold for excluding features (0 to 1, default 0.5): ")
    nan_threshold = float(nan_threshold) if nan_threshold else 0.5
    impute_method = input("Enter NaN imputation method (mean/zero/none, default mean): ").lower() or 'mean'
    if impute_method not in ['mean', 'zero', 'none']:
        impute_method = 'mean'
    
    # Normalize data
    normalize_csv_data(input_csv, output_csv, normalization, nan_threshold, impute_method)

if __name__ == "__main__":
    main()