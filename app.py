import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import internal modules
from database import init_db, log_search, log_prediction, get_search_history
from data_loader import fetch_stock_data, get_stock_info
from indicators import calculate_indicators, get_indicator_explanations
from model import train_and_predict
from recommendation import generate_recommendation

# Initialize SQLite database
init_db()

# --- Page Configurations ---
st.set_page_config(
    page_title="AI Stock Trend Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern typography and alert adjustments
st.markdown("""
<style>
    .reportview-container {
        background-color: #0e1117;
    }
    .metric-card {
        background-color: #1e222b;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #4a90e2;
        margin-bottom: 10px;
    }
    .recommendation-panel {
        padding: 20px;
        border-radius: 8px;
        margin-bottom: 20px;
        border: 1px solid #3e4451;
    }
    .recommendation-buy {
        background-color: rgba(46, 204, 113, 0.15);
        border-left: 6px solid #2ecc71;
    }
    .recommendation-sell {
        background-color: rgba(231, 76, 60, 0.15);
        border-left: 6px solid #e74c3c;
    }
    .recommendation-hold {
        background-color: rgba(241, 196, 15, 0.15);
        border-left: 6px solid #f1c40f;
    }
    .rec-badge {
        font-size: 24px;
        font-weight: bold;
        padding: 5px 15px;
        border-radius: 4px;
        display: inline-block;
    }
    .rec-badge-buy {
        color: #2ecc71;
        background-color: rgba(46, 204, 113, 0.2);
    }
    .rec-badge-sell {
        color: #e74c3c;
        background-color: rgba(231, 76, 60, 0.2);
    }
    .rec-badge-hold {
        color: #f1c40f;
        background-color: rgba(241, 196, 15, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar Inputs ---
st.sidebar.title("🔍 Configuration Panel")
st.sidebar.markdown("Configure stock parameters and analysis settings below.")

# Default preset tickers
preset_tickers = [
    "AAPL", "MSFT", "NVDA", "TSLA", 
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"
]

# Quick selection or custom ticker input
st.sidebar.subheader("Select Stock Ticker")
ticker_choice = st.sidebar.selectbox("Choose a pre-defined Stock Ticker", ["Custom"] + preset_tickers, index=1) # Default AAPL

if ticker_choice == "Custom":
    ticker_input = st.sidebar.text_input("Enter Ticker Symbol (e.g., AMZN, GOOG, SBIN.NS)", "AAPL").strip().upper()
else:
    ticker_input = ticker_choice

# Date Range inputs
st.sidebar.subheader("Analysis Date Range")
default_start = datetime.today() - timedelta(days=365) # 1 Year ago
default_end = datetime.today()

start_date = st.sidebar.date_input("Start Date", default_start)
end_date = st.sidebar.date_input("End Date", default_end)

# Validation of dates
date_range_valid = False
if start_date is None or end_date is None:
    st.sidebar.error("Error: Please select both Start Date and End Date.")
elif start_date >= end_date:
    st.sidebar.error("Error: Start Date must be earlier than End Date.")
else:
    date_range_valid = True

# Force Refresh Action
refresh_btn = st.sidebar.button("⚡ Fetch & Run Analysis", use_container_width=True)

# --- App Header ---
st.title("📈 AI-Powered Stock Market Trend Analysis System")
st.markdown("##### Dynamic Technical Indicators, Machine Learning Predictions & Explainable Recommendations")

# --- Fetch Data & Run Pipeline ---
# Use Session State to preserve fetched data across component interactions
if date_range_valid and ('current_ticker' not in st.session_state or refresh_btn or st.session_state.current_ticker != ticker_input):
    
    st.session_state.current_ticker = ticker_input
    
    with st.spinner(f"Downloading data for {ticker_input} and running pipeline..."):
        # 1. Fetch Metadata
        stock_info = get_stock_info(ticker_input)
        st.session_state.stock_info = stock_info
        
        # 2. Fetch Historical Stock Data
        start_date_str = start_date.strftime("%Y-%m-%d")
        end_date_str = end_date.strftime("%Y-%m-%d")
        
        df_raw = fetch_stock_data(ticker_input, start_date_str, end_date_str)
        
        if df_raw.empty:
            st.session_state.data_error = f"No historical data returned for ticker '{ticker_input}'. Please check the symbol and dates."
            st.session_state.df = pd.DataFrame()
        else:
            st.session_state.data_error = None
            
            # Log Search Query in Database
            log_search(ticker_input, start_date_str, end_date_str)
            
            # 3. Calculate Indicators
            df_indicators = calculate_indicators(df_raw)
            st.session_state.df = df_indicators
            
            # 4. Train Models & Predict
            ml_results = train_and_predict(df_indicators)
            st.session_state.ml_results = ml_results
            
            # 5. Generate Recommendations
            if ml_results.get("success"):
                # Get the latest row of data with computed indicators
                latest_row = df_indicators.iloc[-1].to_dict()
                rec_results = generate_recommendation(latest_row, ml_results)
                st.session_state.rec_results = rec_results
                
                # Log prediction to SQLite
                log_prediction(
                    ticker=ticker_input,
                    current_price=ml_results['current_price'],
                    predicted_price=ml_results['predicted_price'],
                    model_used=ml_results['best_model_name'],
                    mae=ml_results['metrics'][ml_results['best_model_name']]['MAE'],
                    rmse=ml_results['metrics'][ml_results['best_model_name']]['RMSE'],
                    r2=ml_results['metrics'][ml_results['best_model_name']]['R2'],
                    recommendation=rec_results['recommendation'],
                    confidence=rec_results['confidence']
                )
            else:
                st.session_state.rec_results = None

# --- Main Dashboard Rendering ---
if 'data_error' in st.session_state and st.session_state.data_error:
    st.error(st.session_state.data_error)
elif 'df' in st.session_state and not st.session_state.df.empty:
    df = st.session_state.df
    stock_info = st.session_state.stock_info
    ml_results = st.session_state.ml_results
    rec_results = st.session_state.rec_results
    
    # ----------------------------------------------------
    # SECTION 1: Stock Overview Metrics
    # ----------------------------------------------------
    st.markdown("### 📊 Market Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Display Stock Name & Symbol
        st.markdown(
            f"""
            <div class="metric-card">
                <span style="font-size: 14px; color: #a1a1a1; font-weight: 500;">Asset Name</span><br>
                <span style="font-size: 22px; font-weight: bold; color: #ffffff;">{stock_info['name']}</span>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
    with col2:
        # Current Price
        # Try to match the current price formatting (INR or USD)
        currency_sym = "₹" if ".NS" in ticker_input else "$"
        st.metric(
            label="Current Price",
            value=f"{currency_sym}{stock_info['current_price']:.2f}",
            delta=f"{stock_info['daily_change']:.2f} ({stock_info['daily_change_pct']:.2f}%)"
        )
        
    with col3:
        # Previous Close
        st.metric(
            label="Previous Close",
            value=f"{currency_sym}{stock_info['prev_close']:.2f}"
        )
        
    with col4:
        # Volume
        st.metric(
            label="Trading Volume",
            value=f"{stock_info['volume']:,}"
        )
        
    # ----------------------------------------------------
    # SECTION 2 & 3: Interactive Visualizations (Candlestick & Subplots)
    # ----------------------------------------------------
    st.markdown("---")
    st.markdown("### 📉 Technical Analysis Charts")
    
    # Generate Multi-Plot Layout for Candlestick, RSI, and MACD
    fig = make_subplots(
        rows=3, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.05, 
        row_heights=[0.5, 0.25, 0.25]
    )
    
    # Plot 1: Candlestick & Moving Averages (Row 1)
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name="Candlestick",
            increasing_line_color='#2ecc71',
            decreasing_line_color='#e74c3c'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df.index, 
            y=df['MA20'], 
            line=dict(color='#ff9f43', width=1.5), 
            name="MA20"
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df.index, 
            y=df['MA50'], 
            line=dict(color='#4a90e2', width=1.5), 
            name="MA50"
        ),
        row=1, col=1
    )
    
    # Plot 2: RSI Chart (Row 2)
    fig.add_trace(
        go.Scatter(
            x=df.index, 
            y=df['RSI'], 
            line=dict(color='#9b59b6', width=1.5), 
            name="RSI"
        ),
        row=2, col=1
    )
    
    # Add RSI Overbought (70) and Oversold (30) Reference Lines
    fig.add_shape(
        type="line", x0=df.index[0], x1=df.index[-1], y0=70, y1=70,
        line=dict(color="#e74c3c", width=1, dash="dash"),
        row=2, col=1
    )
    fig.add_shape(
        type="line", x0=df.index[0], x1=df.index[-1], y0=30, y1=30,
        line=dict(color="#2ecc71", width=1, dash="dash"),
        row=2, col=1
    )
    
    # Plot 3: MACD Chart (Row 3)
    fig.add_trace(
        go.Scatter(
            x=df.index, 
            y=df['MACD'], 
            line=dict(color='#f1c40f', width=1.5), 
            name="MACD"
        ),
        row=3, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df.index, 
            y=df['MACD_Signal'], 
            line=dict(color='#3498db', width=1.5, dash="dot"), 
            name="Signal Line"
        ),
        row=3, col=1
    )
    
    # Color-coded MACD Histogram
    hist_colors = np.where(df['MACD_Hist'] >= 0, '#2ecc71', '#e74c3c')
    fig.add_trace(
        go.Bar(
            x=df.index, 
            y=df['MACD_Hist'], 
            marker_color=hist_colors, 
            name="Histogram"
        ),
        row=3, col=1
    )
    
    # Styling Plotly Layout
    fig.update_layout(
        height=800,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        margin=dict(l=50, r=50, t=20, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        template="plotly_dark",
        paper_bgcolor="#1e222b",
        plot_bgcolor="#1e222b",
        xaxis=dict(gridcolor="#2d3139"),
        yaxis=dict(title=f"Price ({currency_sym})", gridcolor="#2d3139"),
        xaxis2=dict(gridcolor="#2d3139"),
        yaxis2=dict(title="RSI (0-100)", gridcolor="#2d3139", range=[10, 90]),
        xaxis3=dict(gridcolor="#2d3139"),
        yaxis3=dict(title="MACD", gridcolor="#2d3139")
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # ----------------------------------------------------
    # SECTION 3: Technical Indicator Descriptions
    # ----------------------------------------------------
    st.markdown("### 📚 Indicator Explanations")
    explanations = get_indicator_explanations()
    
    # Columns for beautiful tabular explanations
    exp_col1, exp_col2 = st.columns(2)
    
    with exp_col1:
        with st.expander(f"🔍 {explanations['MA20']['title']}"):
            st.info(explanations["MA20"]["explanation"])
            latest_ma20 = df.iloc[-1]['MA20']
            st.write(f"**Latest Value:** {currency_sym}{latest_ma20:.2f}")
            
        with st.expander(f"🔍 {explanations['MA50']['title']}"):
            st.info(explanations["MA50"]["explanation"])
            latest_ma50 = df.iloc[-1]['MA50']
            st.write(f"**Latest Value:** {currency_sym}{latest_ma50:.2f}")
            
    with exp_col2:
        with st.expander(f"🔍 {explanations['RSI']['title']}"):
            st.info(explanations["RSI"]["explanation"])
            latest_rsi = df.iloc[-1]['RSI']
            status = "Neutral"
            if latest_rsi < 30: status = "Oversold 🟢"
            elif latest_rsi > 70: status = "Overbought 🔴"
            st.write(f"**Latest Value:** {latest_rsi:.2f} ({status})")
            
        with st.expander(f"🔍 {explanations['MACD']['title']}"):
            st.info(explanations["MACD"]["explanation"])
            latest_macd = df.iloc[-1]['MACD']
            latest_sig = df.iloc[-1]['MACD_Signal']
            crossover = "Bullish Crossover 🟢" if latest_macd > latest_sig else "Bearish Crossover 🔴"
            st.write(f"**Latest MACD:** {latest_macd:.4f} | **Signal:** {latest_sig:.4f} ({crossover})")

    # ----------------------------------------------------
    # SECTION 4 & 5: AI Predictions & Recommendations
    # ----------------------------------------------------
    st.markdown("---")
    
    col_ml, col_rec = st.columns([1, 1])
    
    # Section 4: Machine Learning Prediction Panel
    with col_ml:
        st.markdown("### 🤖 ML Next-Day Prediction")
        
        if ml_results.get("success"):
            pred_price = ml_results['predicted_price']
            curr_price = ml_results['current_price']
            price_change = pred_price - curr_price
            price_change_pct = (price_change / curr_price) * 100
            
            # Format display strings
            change_color = "green" if price_change >= 0 else "red"
            change_sym = "▲" if price_change >= 0 else "▼"
            
            st.markdown(f"""
                <div style="background-color: #1e222b; padding: 20px; border-radius: 8px; border: 1px solid #3e4451;">
                    <h5 style="margin-top: 0; color: #a1a1a1;">Predicted Next-Day Close</h5>
                    <h2 style="margin: 5px 0 10px 0; color: #ffffff;">{currency_sym}{pred_price:.2f}</h2>
                    <span style="font-size: 16px; color: {change_color}; font-weight: bold;">
                        {change_sym} {currency_sym}{abs(price_change):.2f} ({price_change_pct:.2f}%)
                    </span>
                    <hr style="margin: 15px 0; border: 0; border-top: 1px solid #3e4451;">
                    <p style="font-size: 14px; margin-bottom: 5px;">
                        <b>Selected Model:</b> <code style="color: #4a90e2;">{ml_results['best_model_name']}</code> (Automatically chosen based on R² score)
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            # Show Model Metrics comparison
            st.markdown("##### 📈 Model Comparison Metrics")
            
            metrics_df = pd.DataFrame(ml_results['metrics']).T
            # Round for cleanliness
            metrics_df = metrics_df.round(4)
            st.table(metrics_df)
            
            st.caption("ℹ️ **R² Score** represents fit quality (higher is better, max 1.0). **MAE** and **RMSE** measure average forecast errors (lower is better).")
        else:
            st.warning(ml_results.get("error", "Failed to calculate machine learning prediction."))
            
    # Section 5: Recommendation Panel
    with col_rec:
        st.markdown("### 🚦 System Recommendation")
        
        if rec_results:
            rec = rec_results['recommendation']
            conf = rec_results['confidence']
            reasons = rec_results['reasons']
            
            # Set CSS class based on recommendation
            rec_class = "recommendation-hold"
            badge_class = "rec-badge-hold"
            if rec == "BUY":
                rec_class = "recommendation-buy"
                badge_class = "rec-badge-buy"
            elif rec == "SELL":
                rec_class = "recommendation-sell"
                badge_class = "rec-badge-sell"
                
            st.markdown(f"""
                <div class="recommendation-panel {rec_class}">
                    <h5 style="margin-top: 0; color: #ffffff; opacity: 0.8;">Actionable Signal</h5>
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                        <span class="rec-badge {badge_class}">{rec}</span>
                        <span style="font-size: 20px; font-weight: bold;">Confidence: {conf:.1f}%</span>
                    </div>
                    <h6 style="color: #ffffff; margin-bottom: 5px;">Reasoning & Signals:</h6>
                    <ul style="margin-top: 0; padding-left: 20px; font-size: 14px; line-height: 1.6;">
                        {"".join(f"<li>{r}</li>" for r in reasons)}
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.info("System Recommendation is unavailable because machine learning could not be executed.")

# --- Sidebar Search History Logger ---
st.sidebar.markdown("---")
st.sidebar.subheader("🕒 Recent Search History")

history = get_search_history(limit=5)
if history:
    for item in history:
        # Create clear click labels
        ticker_lbl = item[0]
        start_lbl = item[1]
        end_lbl = item[2]
        st.sidebar.markdown(f"**{ticker_lbl}** ({start_lbl} to {end_lbl})")
else:
    st.sidebar.caption("No search history recorded yet.")
