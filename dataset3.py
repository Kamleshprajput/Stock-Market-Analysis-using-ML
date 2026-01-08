import yfinance as yf
import pandas as pd

def fetch_open_close_volume(ticker_symbol, start="2025-01-01", end="2025-04-30"):
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(start=start, end=end)

    if df.empty or len(df) < 20:
        raise ValueError("Not enough data to compute features.")
    
    # Keep only Open, Close, and Volume columns
    df = df[['Open', 'Close', 'Volume']]
    
    # Save to CSV
    output_filename = f"{ticker_symbol}_open_close_volume.csv"
    df.to_csv(output_filename)
    print(f"✅ Saved Open, Close, Volume data to {output_filename}")

# Example usage
fetch_open_close_volume("BAJAJFINSV.NS")
