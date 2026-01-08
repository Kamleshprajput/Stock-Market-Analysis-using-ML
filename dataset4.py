import yfinance as yf
import pandas as pd

def calculate_indicators(ticker_symbol, start="2025-01-10", end="2025-05-02"):
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(start=start, end=end)

    if df.empty or len(df) < 50:
        raise ValueError("Not enough data to compute features.")

    # Calculate SMA, EMA, and other indicators
    df['SMA50'] = df['Close'].rolling(50).mean()
    df['SMA60'] = df['Close'].rolling(60).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['EMA60'] = df['Close'].ewm(span=60, adjust=False).mean()
    
    # Additional indicators like RSI, MACD
    df['RSI'] = 100 - (100 / (1 + df['Close'].diff(1).gt(0).rolling(14).mean() / df['Close'].diff(1).lt(0).rolling(14).mean()))
    
    # Save to CSV
    output_filename = f"{ticker_symbol}_indicators.csv"
    df.to_csv(output_filename)
    print(f"✅ Saved Indicators (SMA, EMA, RSI, etc.) to {output_filename}")

# Example usage
calculate_indicators("BEL.NS")
