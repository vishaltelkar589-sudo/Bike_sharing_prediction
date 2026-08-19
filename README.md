# 🚲 Bike Sharing Demand Prediction

An end-to-end machine learning project predicting daily bike rental demand using the
**UCI Bike Sharing Dataset** (Capital Bikeshare, Washington D.C., 2011-2012).

## Project Structure

```
bike_sharing_project/
├── Bike_Sharing_Demand_Prediction.ipynb   # Full interactive notebook (EDA + modeling, pre-executed)
├── bike_sharing_pipeline.py               # Same pipeline as a standalone script
├── requirements.txt                       # Dependencies
├── data/
│   ├── day.csv                            # Daily aggregated data (731 rows) — used for modeling
│   └── hour.csv                           # Hourly data (17,379 rows) — included for extension
└── README.md
```

## Problem Statement

Predict `cnt` — the total number of bikes rented on a given day — from calendar
(season, month, weekday, holiday) and weather features (temperature, humidity, windspeed,
weather situation).

## Workflow

1. **Data Loading & Understanding** — inspect structure, types, missing values
2. **EDA** — distribution of demand, seasonal/weather/weekday patterns, correlation heatmap
3. **Feature Engineering** — drop leakage columns (`casual`, `registered`), encode categoricals
4. **Train/Test Split** — chronological (80/20) split, respecting the time-series nature of the data
5. **Modeling** — Linear Regression, Ridge, Random Forest, Gradient Boosting, XGBoost
6. **Hyperparameter Tuning** — `GridSearchCV` with `TimeSeriesSplit` cross-validation
7. **Evaluation** — RMSE, MAE, R² comparison table + charts
8. **Diagnostics** — actual vs. predicted plots, residual distribution, feature importances

## Results

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Ridge Regression** | **1094.4** | **814.5** | **0.659** |
| Linear Regression | 1103.7 | 804.5 | 0.653 |
| Gradient Boosting | 1187.5 | 1025.0 | 0.599 |
| Random Forest | 1329.3 | 1109.9 | 0.497 |
| XGBoost | 1370.0 | 1110.9 | 0.466 |

A regularized linear model outperformed the tree-based ensembles here — a useful reminder that on
a small dataset (~584 training rows), simpler models with strong linear signal (year-over-year
growth + seasonality + temperature) can generalize better than complex ensembles, which have more
room to overfit.

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook Bike_Sharing_Demand_Prediction.ipynb
```

or run the script version directly:

```bash
python bike_sharing_pipeline.py
```

## Dataset Citation

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894

## Possible Extensions

- Switch to `hour.csv` (17K+ rows) for a larger training set and finer temporal resolution.
- Add lag/rolling-average features for true time-series forecasting.
- Try an LSTM or Prophet model for the time-series structure.
- Wrap the tuned model in a small Flask/FastAPI service or a single-page web app.
