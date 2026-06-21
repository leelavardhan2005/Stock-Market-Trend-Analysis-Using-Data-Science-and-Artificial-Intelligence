# AI-Powered Stock Market Trend Analysis System

A professional, production-quality, and lightweight stock analysis dashboard built using Python, Streamlit, and SQLite. This system fetches live historical stock data dynamically, calculates crucial technical indicators, compares multiple machine learning models (Linear Regression vs. Random Forest Regressor) to predict the next-day closing price, and outputs transparent, explainable recommendations.

This project is tailored specifically for student internship evaluation, optimized to run seamlessly on a standard 8GB RAM laptop without complex microservices, containerization, or heavyweight deep learning dependencies.

---

## 🏗️ Architecture Diagram

```mermaid
graph TD
    User([User Sidebar]) -->|1. Request Ticker & Dates| App[app.py: Streamlit Dashboard]
    App -->|2. Check/Write Logs| DB[database.py: SQLite stock_analysis.db]
    App -->|3. Fetch Stock Data| Loader[data_loader.py: yfinance Fetcher]
    Loader -->|4. Parse Historical Data| App
    App -->|5. Compute Tech Signals| Indicators[indicators.py: Technical Calculations]
    Indicators -->|6. SMA/RSI/MACD Series| App
    App -->|7. Train & Predict| Model[model.py: Linear Regressor / RF Regressor]
    Model -->|8. Comparison Metrics & Prediction| App
    App -->|9. Aggregate Scores| Rec[recommendation.py: Decision Scoring Engine]
    Rec -->|10. Action & Explanations| App
    App -->|11. Display Dashboard UI| User
```

---

## 📂 Project Structure

```text
project/
│
├── app.py                # Streamlit Web Application Dashboard (UI Layout & Charts)
├── data_loader.py        # yfinance API integration for stock data & info retrieval
├── indicators.py         # Technical Indicators calculations (SMA20, SMA50, RSI, MACD)
├── model.py              # ML Pipeline (Linear Regression & Random Forest Training/Evaluation)
├── recommendation.py     # Decision scoring engine (BUY/SELL/HOLD + Confidence + Explanations)
├── database.py           # SQLite manager logging queries and forecasting results
├── requirements.txt      # Python Package dependencies
└── README.md             # Project installation, overview, and architectural docs
```

---

## 🛠️ Modules Breakdown

1. **`app.py`**
   - The central orchestrator and UI layout. Renders interactive metrics cards (Current Price, Daily Change, Volume), custom interactive Plotly subplots (Candlestick chart, RSI line, MACD Histogram), tabbed explanations of indicators, model comparison tables, and custom-styled recommendation cards.
2. **`data_loader.py`**
   - Communicates with yfinance. Handles network error states and ticker validity. Features a robust fallback mechanism to compute market changes from historical data if standard scraped `.info` calls time out.
3. **`indicators.py`**
   - Computes rolling moving averages (SMA20, SMA50), Wilders' Relative Strength Index (RSI), and Moving Average Convergence Divergence (MACD lines, Signal, and Histogram).
4. **`model.py`**
   - Trains Linear Regression and Random Forest Regressor models on historical close and indicator features to predict the target next-day price. Evaluates model performance using MAE, RMSE, and $R^2$ Score on a chronological test split to select the superior model dynamically.
5. **`recommendation.py`**
   - Implements a transparent scoring logic based on four parameters: RSI bounds, MACD crossovers, Moving Average alignments, and ML next-day price direction. Aggregates scores into an action signal (BUY, SELL, or HOLD) and a confidence percentage (50% to 100%).
6. **`database.py`**
   - Manages an internal SQLite database (`stock_analysis.db`). Keeps track of the user search queries and saves the model performance metrics, next-day price prediction, recommendation, and confidence score for auditing or historical reviews.

---

## 🚀 Installation & Running

Follow these simple steps to run the application on your local machine:

### 1. Prerequisites
Ensure you have **Python 3.8+** installed. You can check your version using:
```bash
python --version
```

### 2. Clone or Copy Workspace Files
Ensure all the project files (`app.py`, `data_loader.py`, etc.) are placed in a single directory.

### 3. Install Dependencies
Install all required libraries via `pip`:
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
Launch the dashboard locally:
```bash
streamlit run app.py
```
After running this command, the application will automatically initialize the database schema and open a tab in your default web browser (usually at `http://localhost:8501`).

---

## 📋 Database Schema

The SQLite database (`stock_analysis.db`) contains two tables created automatically at startup:

### `search_history`
| Column Name  | Data Type | Constraints / Description |
| :---         | :---      | :--- |
| `id`         | INTEGER   | PRIMARY KEY AUTOINCREMENT |
| `ticker`     | TEXT      | Stock Ticker Symbol (uppercase) |
| `start_date` | TEXT      | Analysis start date string |
| `end_date`   | TEXT      | Analysis end date string |
| `timestamp`  | TEXT      | Record entry timestamp |

### `predictions`
| Column Name       | Data Type | Constraints / Description |
| :---              | :---      | :--- |
| `id`              | INTEGER   | PRIMARY KEY AUTOINCREMENT |
| `ticker`          | TEXT      | Stock Ticker Symbol |
| `timestamp`       | TEXT      | Record entry timestamp |
| `current_price`   | REAL      | Close price on target day |
| `predicted_price` | REAL      | Predicted next-day close price |
| `model_used`      | TEXT      | Winning ML model name |
| `mae`             | REAL      | Mean Absolute Error of model |
| `rmse`            | REAL      | Root Mean Squared Error of model |
| `r2`              | REAL      | $R^2$ Score of model |
| `recommendation`  | TEXT      | Generated signal (BUY/SELL/HOLD) |
| `confidence`      | REAL      | System confidence percentage |

---

## 🔮 Future Scope

To extend the system for future work or advanced studies:
- **Sentiment Integration**: Scrape financial news headlines or Twitter feeds using lightweight NLP toolkits (e.g., TextBlob or VADER) to add news sentiment scores into the recommendation engine.
- **Backtesting Module**: Develop a simulation engine that tests the system's BUY/SELL/HOLD recommendations over historical data to evaluate hypothetical portfolio returns.
- **Enhanced Feature Engineering**: Include additional inputs like ATR (Average True Range) for volatility, Bollinger Bands, or volume-weighted indicators to improve ML regression performance.
