import sqlite3
import os
from datetime import datetime

DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "stock_analysis.db")

def get_connection(db_path=DEFAULT_DB_PATH):
    """Returns a SQLite connection to the specified database path."""
    return sqlite3.connect(db_path)

def init_db(db_path=DEFAULT_DB_PATH):
    """Initializes the database and creates tables if they do not exist."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    
    # Create search_history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS search_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)
    
    # Create predictions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            current_price REAL NOT NULL,
            predicted_price REAL NOT NULL,
            model_used TEXT NOT NULL,
            mae REAL NOT NULL,
            rmse REAL NOT NULL,
            r2 REAL NOT NULL,
            recommendation TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    """)
    
    conn.commit()
    conn.close()

def log_search(ticker, start_date, end_date, db_path=DEFAULT_DB_PATH):
    """Logs a user search event into search_history."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO search_history (ticker, start_date, end_date, timestamp)
        VALUES (?, ?, ?, ?)
    """, (ticker.upper(), start_date, end_date, timestamp))
    conn.commit()
    conn.close()

def log_prediction(ticker, current_price, predicted_price, model_used, mae, rmse, r2, recommendation, confidence, db_path=DEFAULT_DB_PATH):
    """Logs a machine learning prediction and recommendation event."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO predictions (ticker, timestamp, current_price, predicted_price, model_used, mae, rmse, r2, recommendation, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (ticker.upper(), timestamp, current_price, predicted_price, model_used, mae, rmse, r2, recommendation, confidence))
    conn.commit()
    conn.close()

def get_search_history(limit=10, db_path=DEFAULT_DB_PATH):
    """Retrieves the recent search history records."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT ticker, start_date, end_date, timestamp 
        FROM search_history 
        ORDER BY id DESC 
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_recent_predictions(limit=10, db_path=DEFAULT_DB_PATH):
    """Retrieves the recent prediction records."""
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT ticker, timestamp, current_price, predicted_price, model_used, recommendation, confidence 
        FROM predictions 
        ORDER BY id DESC 
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows
