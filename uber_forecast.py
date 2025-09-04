import warnings
warnings.filterwarnings("ignore")
import os
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# ======================================
# Helper Functions
# ======================================
def PlotDecomposition(result):
    plt.figure(figsize=(22,18))
    plt.subplot(4,1,1)
    plt.plot(result.observed,label='Observed',lw=1)
    plt.legend(loc='upper left')
    plt.subplot(4,1,2)
    plt.plot(result.trend,label='Trend',lw=1)
    plt.legend(loc='upper left')
    plt.subplot(4, 1, 3)
    plt.plot(result.seasonal, label='Seasonality',lw=1)
    plt.legend(loc='upper left')
    plt.subplot(4, 1, 4)
    plt.plot(result.resid, label='Residuals',lw=1)
    plt.legend(loc='upper left')
    plt.show()

def PlotPredictions(plots,title):
    plt.figure(figsize=(18, 8))
    for plot in plots:
        plt.plot(plot[0], plot[1], label=plot[2], linestyle=plot[3],
                 color=plot[4],lw=1)
    plt.xlabel('Date')
    plt.ylabel("Trips")
    plt.title(title)
    plt.legend()
    plt.xticks(rotation=30, ha='right')
    plt.show()

def create_lagged_features(data, window_size):
    X, y = [], []
    for i in range(len(data)- window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])
    return np.array(X), np.array(y)

# ======================================
# Data Loading (Your Code)
# ======================================
uber2014_raw = pd.read_csv('Uber-Jan-Feb-FOIL.csv')
timestamp_column_name = 'date'

try:
    uber2014_raw[timestamp_column_name] = pd.to_datetime(uber2014_raw[timestamp_column_name])
except ValueError:
    uber2014_raw[timestamp_column_name] = pd.to_datetime(uber2014_raw[timestamp_column_name], format='%m/%d/%Y %H:%M:%S')

uber2014_raw = uber2014_raw.sort_values(by=timestamp_column_name)
uber2014_raw = uber2014_raw.set_index(timestamp_column_name)

uber2014 = uber2014_raw[['trips']].rename(columns={'trips': 'Count'})
uber2014.index.name = 'Date'

# ======================================
# Feature Engineering: Lag Features
# ======================================
window_size = 5  # number of past observations to use
values = uber2014['Count'].values
X, y = create_lagged_features(values, window_size)

# Train-Test Split
split_index = int(len(X) * 0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# Corresponding dates for plotting
dates = uber2014.index[window_size:]
train_dates = dates[:split_index]
test_dates = dates[split_index:]

# ======================================
# Random Forest Model (Best Params)
# ======================================
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=30,
    min_samples_leaf=2,
    min_samples_split=5,
    max_features=None,
    random_state=42
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# ======================================
# XGBoost Model (Best Params)
# ======================================
xgb_model = XGBRegressor(
    n_estimators=100,
    max_depth=9,
    learning_rate=0.1,
    subsample=1.0,
    colsample_bytree=1.0,
    random_state=42
)
xgb_model.fit(X_train, y_train)
xgb_predictions = xgb_model.predict(X_test)

# ======================================
# Evaluation Function
# ======================================
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    print(f"{model_name} Performance:")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAPE : {mape:.4f}%")
    print(f"  R²   : {r2:.4f}")
    print("-" * 40)

# Evaluate both models
evaluate_model(y_test, rf_predictions, "Random Forest")
evaluate_model(y_test, xgb_predictions, "XGBoost")

# ======================================
# Plot Predictions
# ======================================
PlotPredictions([
    (test_dates, y_test, "Actual", "-", "blue"),
    (test_dates, rf_predictions, "Random Forest", "--", "green"),
    (test_dates, xgb_predictions, "XGBoost", "--", "red")
], "Actual vs Predicted Trips")

# ======================================
# Feature Importance (Random Forest & XGBoost)
# ======================================
plt.figure(figsize=(12, 6))
plt.bar(range(window_size), rf_model.feature_importances_)
plt.title("Random Forest Feature Importance")
plt.xlabel("Lag Features")
plt.ylabel("Importance")
plt.show()

xgb.plot_importance(xgb_model)
plt.title("XGBoost Feature Importance")
plt.show()
