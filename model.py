import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def train_and_predict(df: pd.DataFrame):
    """
    Trains Linear Regression and Random Forest models on historical stock data,
    evaluates both using MAE, RMSE, and R2, selects the better model, and
    predicts the next-day close price.
    
    Returns:
    - Dict with prediction results, metrics, and model names.
    """
    # 1. Prepare data
    df_clean = df.copy()
    
    # Required features
    feature_cols = ['Close', 'MA20', 'MA50', 'RSI', 'MACD']
    
    # Check if there are enough rows with non-null features
    df_clean = df_clean.dropna(subset=feature_cols)
    if len(df_clean) < 30:
        return {
            "success": False,
            "error": "Insufficient historical data to train models. At least 30 trading days of clean indicator data (approx. 80 calendar days) are required."
        }
        
    # Create target (Next Day Close Price)
    df_clean['Target'] = df_clean['Close'].shift(-1)
    
    # Save the last row for the actual next-day prediction (its Target is NaN)
    prediction_features = df_clean.iloc[-1:][feature_cols]
    current_price = float(df_clean.iloc[-1]['Close'])
    
    # Drop the last row from train/test set since it has no target
    train_val_df = df_clean.dropna(subset=['Target'])
    
    # Chronological Split (80% train, 20% test) to prevent look-ahead bias
    split_idx = int(len(train_val_df) * 0.8)
    train_df = train_val_df.iloc[:split_idx]
    test_df = train_val_df.iloc[split_idx:]
    
    X_train = train_df[feature_cols]
    y_train = train_df['Target']
    X_test = test_df[feature_cols]
    y_test = test_df['Target']
    
    # Ensure there is enough data in train and test sets
    if len(X_train) < 10 or len(X_test) < 3:
        return {
            "success": False,
            "error": "Insufficient data in train/test splits. Please select a larger date range."
        }
        
    # 2. Train and evaluate Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
    lr_r2 = r2_score(y_test, lr_pred)
    
    # 3. Train and evaluate Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    rf_r2 = r2_score(y_test, rf_pred)
    
    # 4. Compare models and select the better one based on R2 Score (or RMSE if R2 is identical)
    # Note: R2 score can be negative. We select the maximum of the two.
    if lr_r2 >= rf_r2:
        best_model_name = "Linear Regression"
        best_model = lr_model
    else:
        best_model_name = "Random Forest Regressor"
        best_model = rf_model
        
    # Predict the next-day close price
    predicted_price = float(best_model.predict(prediction_features)[0])
    
    # Compile performance comparison dict
    comparison = {
        "Linear Regression": {
            "MAE": lr_mae,
            "RMSE": lr_rmse,
            "R2": lr_r2
        },
        "Random Forest Regressor": {
            "MAE": rf_mae,
            "RMSE": rf_rmse,
            "R2": rf_r2
        }
    }
    
    return {
        "success": True,
        "current_price": current_price,
        "predicted_price": predicted_price,
        "best_model_name": best_model_name,
        "metrics": comparison,
        "feature_importance": get_feature_importance(rf_model, feature_cols) if best_model_name == "Random Forest Regressor" else None
    }

def get_feature_importance(rf_model, features):
    """Utility to get feature importances from Random Forest model."""
    importances = rf_model.feature_importances_
    return dict(zip(features, [float(x) for x in importances]))
