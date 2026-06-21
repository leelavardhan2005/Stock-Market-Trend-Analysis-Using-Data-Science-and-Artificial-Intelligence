import pandas as pd
import numpy as np

def generate_recommendation(latest_indicators: dict, ml_result: dict) -> dict:
    """
    Scoring engine to generate Buy/Sell/Hold recommendation with a confidence score and explanation.
    
    Parameters:
    - latest_indicators: Dict containing latest Close, MA20, MA50, RSI, MACD, MACD_Signal, MACD_Hist
    - ml_result: Dict containing ML prediction success, predicted_price, and current_price
    
    Returns:
    - Dict with recommendation (BUY/SELL/HOLD), confidence score, and list of reasons.
    """
    reasons = []
    scores = {}
    
    # 1. RSI Scoring
    rsi = latest_indicators.get('RSI')
    if pd.isna(rsi):
        scores['RSI'] = 0
        reasons.append("RSI: No data available (requires 14 periods of history).")
    elif rsi < 30:
        scores['RSI'] = 25
        reasons.append(f"RSI indicator shows oversold conditions ({rsi:.1f} < 30), suggesting a high probability of a bullish rebound.")
    elif rsi < 40:
        scores['RSI'] = 15
        reasons.append(f"RSI is low ({rsi:.1f} < 40), leaning bullish.")
    elif rsi > 70:
        scores['RSI'] = -25
        reasons.append(f"RSI indicator shows overbought conditions ({rsi:.1f} > 70), suggesting a high probability of a bearish correction.")
    elif rsi > 60:
        scores['RSI'] = -15
        reasons.append(f"RSI is high ({rsi:.1f} > 60), leaning bearish.")
    else:
        scores['RSI'] = 0
        reasons.append(f"RSI is neutral ({rsi:.1f}), showing balanced buying and selling pressure.")
        
    # 2. MACD Scoring
    macd = latest_indicators.get('MACD')
    macd_sig = latest_indicators.get('MACD_Signal')
    macd_hist = latest_indicators.get('MACD_Hist')
    
    if pd.isna(macd) or pd.isna(macd_sig):
        scores['MACD'] = 0
        reasons.append("MACD: Insufficient historical data.")
    elif macd > macd_sig:
        # Bullish crossover
        if macd_hist > 0:
            scores['MACD'] = 25
            reasons.append(f"MACD line is above the signal line (positive histogram of {macd_hist:.4f}), indicating a strong bullish momentum crossover.")
        else:
            scores['MACD'] = 15
            reasons.append("MACD is above the signal line, but momentum is weakening.")
    else:
        # Bearish crossover
        if macd_hist < 0:
            scores['MACD'] = -25
            reasons.append(f"MACD line is below the signal line (negative histogram of {macd_hist:.4f}), indicating a strong bearish momentum crossover.")
        else:
            scores['MACD'] = -15
            reasons.append("MACD is below the signal line, but downward momentum is decelerating.")

    # 3. Moving Average Trend Scoring
    close = latest_indicators.get('Close')
    ma20 = latest_indicators.get('MA20')
    ma50 = latest_indicators.get('MA50')
    
    if pd.isna(ma20) or pd.isna(ma50):
        scores['MA_Trend'] = 0
        reasons.append("Moving Averages: Insufficient data for 20-day or 50-day window.")
    elif close > ma20 and ma20 > ma50:
        scores['MA_Trend'] = 25
        reasons.append(f"Moving Averages show a clear bullish trend (Price > MA20 > MA50). Price: {close:.2f}, MA20: {ma20:.2f}, MA50: {ma50:.2f}.")
    elif close < ma20 and ma20 < ma50:
        scores['MA_Trend'] = -25
        reasons.append(f"Moving Averages show a clear bearish trend (Price < MA20 < MA50). Price: {close:.2f}, MA20: {ma20:.2f}, MA50: {ma50:.2f}.")
    elif ma20 > ma50 and close < ma20:
        scores['MA_Trend'] = 10
        reasons.append(f"Medium-term uptrend is intact (MA20 > MA50), but the price has temporarily dipped below the short-term MA20 support line.")
    elif ma20 < ma50 and close > ma20:
        scores['MA_Trend'] = -10
        reasons.append(f"Medium-term downtrend is intact (MA20 < MA50), despite a short-term price bounce above the MA20 resistance line.")
    else:
        scores['MA_Trend'] = 0
        reasons.append("Moving averages indicate a sideways or consolidating market trend.")

    # 4. Machine Learning Scoring
    if not ml_result or not ml_result.get('success'):
        scores['ML'] = 0
        reasons.append("Machine Learning: Prediction unavailable or model training failed.")
    else:
        pred_price = ml_result['predicted_price']
        curr_price = ml_result['current_price']
        pct_change = ((pred_price - curr_price) / curr_price) * 100
        best_model = ml_result['best_model_name']
        
        if pct_change >= 1.0:
            scores['ML'] = 25
            reasons.append(f"Selected ML model ({best_model}) predicts a next-day price increase of {pct_change:.2f}% (Bullish). Target: {pred_price:.2f}.")
        elif pct_change > 0:
            scores['ML'] = 15
            reasons.append(f"Selected ML model ({best_model}) predicts a slight next-day price increase of {pct_change:.2f}% (Slightly Bullish). Target: {pred_price:.2f}.")
        elif pct_change <= -1.0:
            scores['ML'] = -25
            reasons.append(f"Selected ML model ({best_model}) predicts a next-day price drop of {abs(pct_change):.2f}% (Bearish). Target: {pred_price:.2f}.")
        else:
            scores['ML'] = -15
            reasons.append(f"Selected ML model ({best_model}) predicts a slight next-day price drop of {abs(pct_change):.2f}% (Slightly Bearish). Target: {pred_price:.2f}.")

    # Sum of scores: min: -100, max: 100
    total_score = sum(scores.values())
    
    # Decision boundaries
    if total_score >= 35:
        recommendation = "BUY"
    elif total_score <= -35:
        recommendation = "SELL"
    else:
        recommendation = "HOLD"
        
    # Calculate confidence percentage (ranges from 50% to 100%)
    confidence = 50 + (abs(total_score) / 100) * 50
    confidence = min(max(confidence, 50.0), 100.0) # bound check
    
    return {
        "recommendation": recommendation,
        "confidence": confidence,
        "score": total_score,
        "reasons": reasons,
        "component_scores": scores
    }
