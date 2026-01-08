import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# List of Indian stock symbols
stocks = ["BEL.NS"]

# Time period
end_date = datetime.today()
start_date = end_date - timedelta(days=120)

# List to collect features
all_data = []

for ticker in stocks:
    print(f"🔍 Processing {ticker}")
    try:
        data = yf.download(ticker, start=start_date, end=end_date)

        if data.empty or len(data) < 6:
            print(f"⚠️ Not enough data for {ticker}")
            continue

        # Calculate features
        data['feature 1'] = np.log(np.abs(data['Close'] - data['Close'].shift(5)))
        data['feature 2'] = np.log(data['High'] / data['Low'])
        data['feature 3'] = data['Close'] / data['Close'].shift(1)
        data['feature 4'] = data['Open'] / data['Close'].shift(1)
        data['feature 5'] = data['High'] / data['Close'].shift(1)
        data['feature 6'] = data['Low'] / data['Close'].shift(1)

        data = data.dropna()

        # Append row-wise, only actual float values, not Series
        for date, row in data.iterrows():
            all_data.append({
                'stock name': ticker,
                'date': date.strftime('%Y-%m-%d'),
                'feature 1': float(row['feature 1']),
                'feature 2': float(row['feature 2']),
                'feature 3': float(row['feature 3']),
                'feature 4': float(row['feature 4']),
                'feature 5': float(row['feature 5']),
                'feature 6': float(row['feature 6']),
            })

    except Exception as e:
        print(f"❌ Error processing {ticker}: {e}")

# Save final clean dataset
df_final = pd.DataFrame(all_data)
df_final.to_csv("bel.csv", index=False)
print("\n✅ Clean CSV saved as 'clean_stock_features.csv'")

