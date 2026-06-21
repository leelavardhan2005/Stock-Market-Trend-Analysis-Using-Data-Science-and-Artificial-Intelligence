import pandas as pd
import numpy as np

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates technical indicators and appends them to the input DataFrame.
    
    Indicators:
    - MA20 (20-Day Simple Moving Average)
    - MA50 (50-Day Simple Moving Average)
    - RSI (Relative Strength Index - 14 Days)
    - MACD (Moving Average Convergence Divergence)
    """
    if df.empty:
        return df
        
    df = df.copy()
    
    # 1. Moving Averages
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    
    # 2. Relative Strength Index (RSI - 14 Days)
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # Wilder's Exponential Moving Average for RSI
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    
    rs = avg_gain / avg_loss
    # Handle division by zero
    df['RSI'] = 100 - (100 / (1 + rs))
    # Fill first 14 values with NaN as we need 14 periods
    df.loc[df.index[:14], 'RSI'] = np.nan
    
    # 3. MACD (12, 26, 9 days)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
    
    return df

def get_indicator_explanations() -> dict:
    """
    Returns standard explanations for each technical indicator.
    """
    return {
        "MA20": {
            "title": "20-Day Simple Moving Average (SMA20)",
            "explanation": "Calculates the average price over the last 20 days. It filters out short-term noise to show the short-term trend. When the stock price is above MA20, it suggests a short-term upward trend."
        },
        "MA50": {
            "title": "50-Day Simple Moving Average (SMA50)",
            "explanation": "Calculates the average price over the last 50 days. It represents the medium-term trend. A price consistently above MA50 signals a strong medium-term uptrend. A crossover where MA20 crosses above MA50 is a bullish signal (Golden Cross)."
        },
        "RSI": {
            "title": "Relative Strength Index (RSI)",
            "explanation": "A momentum oscillator that measures the speed and change of price movements on a scale from 0 to 100. Traditionally, an RSI above 70 indicates a stock is overbought (potentially overvalued, signaling a sell/reversal), while an RSI below 30 indicates it is oversold (potentially undervalued, signaling a buy/rebound)."
        },
        "MACD": {
            "title": "Moving Average Convergence Divergence (MACD)",
            "explanation": "A trend-following momentum indicator showing the relationship between two moving averages of a stock's price. When the MACD line crosses above the Signal line, it is a bullish signal (buy). When the MACD line crosses below the Signal line, it is a bearish signal (sell)."
        }
    }
