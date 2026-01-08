import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# Function to process each company and apply HMM
def process_company_data(company_df, company_name):
    # Prepare the features for HMM (log(Price changes, ratios, etc.))
    features = ["feature 1", "feature 2", "feature 3", "feature 4", "feature 5", "feature 6"]
    
    # Ensure the features are numeric
    company_df[features] = company_df[features].apply(pd.to_numeric, errors='coerce')

    # Check for any missing values and handle them (using forward fill for simplicity)
    company_df[features] = company_df[features].fillna(method='ffill')

    # Standardize the features (important for HMM)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(company_df[features])

    # Create the HMM model with 3 hidden states: Bull, Bear, and Hold
    hmm_model = GaussianHMM(n_components=3, covariance_type="diag", n_iter=1000)
    
    # Fit the HMM model on the features
    hmm_model.fit(scaled_features)

    # Predict the hidden states for each time step
    states = hmm_model.predict(scaled_features)

    # Map states to labels
    state_labels = {0: "Hold", 1: "Bull", 2: "Bear"}
    company_df['State'] = [state_labels[state] for state in states]

    # Save the output to a new CSV file with predicted states
    output_filename = f"{company_name}_hmm_output.csv"
    company_df.to_csv(output_filename, index=False)
    print(f"Results for {company_name} saved to {output_filename}")


# Function to read and process the CSV
def process_all_companies(input_csv):
    # Read the data, parse date and handle the correct format
    df = pd.read_csv(input_csv, parse_dates=['date'], dayfirst=True)

    # Check column names to ensure correctness
    print("Columns in CSV:", df.columns.tolist())

    # Process each unique company by iterating through 'Name' or appropriate column
    company_names = df['name'].unique()
    
    for company_name in company_names:
        # Filter the company's data
        company_df = df[df['name'] == company_name]
        
        # Process the company data and apply HMM
        process_company_data(company_df, company_name)


# Main function to run the script
def main():
    # Input CSV file path
    input_csv = "bel.csv"  # Replace with your actual CSV file path

    # Process all companies in the CSV
    process_all_companies(input_csv)


if __name__ == "__main__":
    main()
