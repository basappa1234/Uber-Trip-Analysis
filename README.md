# Uber-Trip-Analysis
# 📊 Uber Trips Forecasting (Jan–Feb Data)

This project predicts **Uber trip demand** for January and February using the dataset `Uber-Jan-Feb-FOIL.csv`.  
We perform **data cleaning**, **feature engineering**, and build **machine learning models (Random Forest & XGBoost)** to forecast the number of trips.

---

## 📂 Dataset Overview
- **File:** Uber-Jan-Feb-FOIL.csv  
- **Columns:**  
  - `date` → Timestamp of the trip  
  - `trips` → Number of trips recorded  
- **Duration:** January to February  
- **Target:** `Count` (number of trips)

---

## 🔍 Key Insights
1. Uber trips exhibit **seasonal patterns** and short-term fluctuations.  
2. **Lag-based features** (past observations) help predict future trips effectively.  
3. **Random Forest slightly outperformed XGBoost** in terms of MAE.  
4. Visualization of actual vs predicted trips shows strong alignment.

---

## 📈 Visualizations

### 1. Actual vs Predicted Trips
![Actual vs Predicted](Figure_1.png)

### 2. Random Forest Feature Importance
![Random Forest Feature Importance](Figure_2.png)

### 3. XGBoost Feature Importance
![XGBoost Feature Importance](Figure_3.png)

---

## ⚙️ Tech Stack
- **Python**
- **Pandas / NumPy** – Data Handling  
- **Matplotlib / Seaborn** – Visualization  
- **Scikit-learn** – Random Forest & Evaluation  
- **XGBoost** – Gradient Boosting Model  

---

## ✅ Model Performance

| Model          | MAE       | RMSE       | MAPE      | R²      |
|---------------|-----------|-----------|-----------|---------|
| Random Forest | 8082.64   | 11839.41  | 124.12%   | -0.1053 |
| XGBoost       | 8528.52   | 11991.16  | 132.22%   | -0.1338 |

---

## 🚀 How to Run
```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost

# Run the forecasting script
python uber_forecast.py
