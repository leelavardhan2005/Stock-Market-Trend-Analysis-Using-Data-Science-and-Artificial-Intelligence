import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def fetch_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Downloads historical stock data from yfinance.
    
    Parameters:
    - ticker: Ticker symbol (e.g., 'AAPL', 'RELIANCE.NS')
    - start_date: Start date string (YYYY-MM-DD)
    - end_date: End date string (YYYY-MM-DD)
    
    Returns:
    - pd.DataFrame containing historical stock data.
    """
    ticker_clean = ticker.strip().upper()
    try:
        # Download data
        df = yf.download(ticker_clean, start=start_date, end=end_date, progress=False)
        
        # Check if empty
        if df.empty:
            return pd.DataFrame()
            
        # Clean column names (sometimes yfinance returns multi-index columns if download is called directly)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        # Ensure standard columns exist
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col} in fetched data.")
                
        # Return sorted data
        return df.sort_index()
    except Exception as e:
        print(f"Error fetching data for {ticker_clean}: {e}")
        return pd.DataFrame()

def get_stock_info(ticker: str) -> dict:
    """
    Fetches real-time or recent stock metadata.
    Uses yfinance Ticker info with a fallback to historical data if info fails.
    
    Returns:
    - Dictionary with keys: 'current_price', 'daily_change', 'daily_change_pct', 'volume', 'prev_close', 'name'
    """
    ticker_clean = ticker.strip().upper()
    info = {
        'current_price': 0.0,
        'daily_change': 0.0,
        'daily_change_pct': 0.0,
        'volume': 0,
        'prev_close': 0.0,
        'name': ticker_clean
    }
    
    try:
        yf_ticker = yf.Ticker(ticker_clean)
        
        # Try fetching using history for the last 5 days first (reliable, avoids scrape blocks)
        hist = yf_ticker.history(period="5d")
        if not hist.empty:
            # We sort ascending just in case
            hist = hist.sort_index()
            if len(hist) >= 1:
                latest_row = hist.iloc[-1]
                info['current_price'] = float(latest_row['Close'])
                info['volume'] = int(latest_row['Volume'])
                
                if len(hist) >= 2:
                    prev_row = hist.iloc[-2]
                    info['prev_close'] = float(prev_row['Close'])
                    info['daily_change'] = info['current_price'] - info['prev_close']
                    info['daily_change_pct'] = (info['daily_change'] / info['prev_close']) * 100
                else:
                    info['prev_close'] = float(latest_row['Open'])
                    info['daily_change'] = info['current_price'] - info['prev_close']
                    info['daily_change_pct'] = (info['daily_change'] / info['prev_close']) * 100 if info['prev_close'] != 0 else 0.0
            
            # Try to get the name, fast_info doesn't hit standard scrape block
            try:
                info['name'] = yf_ticker.fast_info.get('currency', ticker_clean)
                # If name isn't descriptive, keep ticker_clean
            except:
                pass
                
            # If we can get standard info (name) without failing, update it
            try:
                raw_info = yf_ticker.info
                if raw_info and 'longName' in raw_info:
                    info['name'] = raw_info['longName']
                elif raw_info and 'shortName' in raw_info:
                    info['name'] = raw_info['shortName']
            except:
                # Fallback to ticker name
                pass
                
            return info
            
        # Fallback to regular info if history is somehow empty
        raw_info = yf_ticker.info
        if raw_info:
            info['current_price'] = raw_info.get('regularMarketPrice') or raw_info.get('currentPrice') or raw_info.get('previousClose') or 0.0
            info['prev_close'] = raw_info.get('regularMarketPreviousClose') or raw_info.get('previousClose') or info['current_price']
            info['volume'] = raw_info.get('regularMarketVolume') or raw_info.get('volume') or 0
            info['name'] = raw_info.get('longName') or raw_info.get('shortName') or ticker_clean
            
            if info['current_price'] and info['prev_close']:
                info['daily_change'] = info['current_price'] - info['prev_close']
                info['daily_change_pct'] = (info['daily_change'] / info['prev_close']) * 100
                
    except Exception as e:
        print(f"Error fetching stock info for {ticker_clean}: {e}")
        
    return info
