import matplotlib
matplotlib.use("Agg")

#!/usr/bin/env python
# coding: utf-8

# # 🚲 Bike Sharing Demand Prediction
# 
# **Internship Project — Machine Learning**
# 
# ### Objective
# Predict the total count of bike rentals (`cnt`) on a given day using the **UCI Bike Sharing Dataset**,
# based on seasonal, calendar, and weather features.
# 
# ### Dataset
# - **Source:** UCI Machine Learning Repository — *Bike Sharing Dataset* (Fanaee-T & Gama, 2013)
# - **File used:** `day.csv` (daily aggregated rental counts, Jan 2011 – Dec 2012, 731 records)
# - **Target variable:** `cnt` — total count of rental bikes (casual + registered users)
# 
# ### Project Workflow
# 1. Data Loading & Understanding
# 2. Exploratory Data Analysis (EDA)
# 3. Feature Engineering
# 4. Train / Test Split (time-based, since this is time-series data)
# 5. Model Building (Linear Regression, Ridge, Random Forest, Gradient Boosting, XGBoost)
# 6. Hyperparameter Tuning
# 7. Model Evaluation & Comparison
# 8. Feature Importance & Conclusions
# 

# ## 1. Imports

# In[1]:


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from xgboost import XGBRegressor

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"

RANDOM_STATE = 42


# ## 2. Load & Understand the Data

# In[2]:


df = pd.read_csv("data/day.csv")
print("Shape:", df.shape)
df.head()


# In[3]:


df.info()


# In[4]:


df.describe().T


# In[5]:


# Check for missing values
df.isnull().sum()


# ### Column Reference
# 
# | Column | Description |
# |---|---|
# | `instant` | Record index |
# | `dteday` | Date |
# | `season` | 1: Spring, 2: Summer, 3: Fall, 4: Winter |
# | `yr` | Year (0: 2011, 1: 2012) |
# | `mnth` | Month (1-12) |
# | `holiday` | Whether the day is a holiday |
# | `weekday` | Day of the week (0-6) |
# | `workingday` | 1 if neither weekend nor holiday |
# | `weathersit` | 1: Clear, 2: Mist/Cloudy, 3: Light Rain/Snow, 4: Heavy Rain/Snow |
# | `temp` | Normalized temperature (Celsius) |
# | `atemp` | Normalized "feels-like" temperature |
# | `hum` | Normalized humidity |
# | `windspeed` | Normalized wind speed |
# | `casual` | Count of casual (non-registered) users |
# | `registered` | Count of registered users |
# | `cnt` | **Target** — total rental count (casual + registered) |
# 

# ## 3. Exploratory Data Analysis (EDA)

# In[6]:


df['dteday'] = pd.to_datetime(df['dteday'])

season_map = {1: 'Spring', 2: 'Summer', 3: 'Fall', 4: 'Winter'}
weather_map = {1: 'Clear', 2: 'Mist/Cloudy', 3: 'Light Rain/Snow', 4: 'Heavy Rain/Snow'}
weekday_map = {0: 'Sun', 1: 'Mon', 2: 'Tue', 3: 'Wed', 4: 'Thu', 5: 'Fri', 6: 'Sat'}

df['season_label'] = df['season'].map(season_map)
df['weather_label'] = df['weathersit'].map(weather_map)
df['weekday_label'] = df['weekday'].map(weekday_map)


# In[7]:


fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(df['cnt'], kde=True, ax=axes[0], color='steelblue')
axes[0].set_title("Distribution of Daily Rental Count")
axes[0].set_xlabel("Count")

sns.lineplot(data=df, x='dteday', y='cnt', ax=axes[1], color='darkorange')
axes[1].set_title("Rental Count Over Time (2011-2012)")
axes[1].set_xlabel("Date")
plt.tight_layout()
plt.show()


# In[8]:


fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.boxplot(data=df, x='season_label', y='cnt', ax=axes[0, 0],
            order=['Spring', 'Summer', 'Fall', 'Winter'], palette='Set2')
axes[0, 0].set_title("Rentals by Season")

sns.boxplot(data=df, x='weather_label', y='cnt', ax=axes[0, 1], palette='Set3')
axes[0, 1].set_title("Rentals by Weather Situation")
axes[0, 1].tick_params(axis='x', rotation=15)

sns.boxplot(data=df, x='weekday_label', y='cnt', ax=axes[1, 0],
            order=['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'], palette='coolwarm')
axes[1, 0].set_title("Rentals by Day of Week")

sns.boxplot(data=df, x='workingday', y='cnt', ax=axes[1, 1], palette='pastel')
axes[1, 1].set_title("Rentals: Working Day vs Non-Working Day")

plt.tight_layout()
plt.show()


# In[9]:


fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, ['temp', 'hum', 'windspeed']):
    sns.scatterplot(data=df, x=col, y='cnt', hue='season_label', ax=ax, alpha=0.6, legend=(col=='windspeed'))
    ax.set_title(f"Count vs {col}")
plt.tight_layout()
plt.show()


# In[10]:


plt.figure(figsize=(10, 7))
corr_cols = ['temp', 'atemp', 'hum', 'windspeed', 'casual', 'registered', 'cnt', 'season', 'mnth', 'weathersit', 'workingday', 'holiday']
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# **EDA Takeaways**
# - Rentals show a clear **seasonal pattern**: highest in Fall/Summer, lowest in Spring/Winter.
# - `temp` and `atemp` are strongly positively correlated with `cnt`; they're also highly correlated with each other (multicollinearity — we'll keep only one).
# - `hum` and `windspeed` show a mild negative relationship with rentals.
# - `weathersit` = Heavy Rain/Snow drastically reduces rentals.
# - `casual` + `registered` = `cnt` exactly, so these two columns must be **dropped** before modeling (they would leak the target).
# 

# ## 4. Feature Engineering

# In[11]:


model_df = df.drop(columns=['instant', 'dteday', 'casual', 'registered',
                             'season_label', 'weather_label', 'weekday_label', 'atemp'])

# Treat these as categorical for one-hot encoding
categorical_features = ['season', 'yr', 'mnth', 'holiday', 'weekday', 'workingday', 'weathersit']
numerical_features = ['temp', 'hum', 'windspeed']

X = model_df.drop(columns=['cnt'])
y = model_df['cnt']

print("Features used:", list(X.columns))
print("Shape:", X.shape)


# ## 5. Train / Test Split
# 
# Since this is **time-series data** (daily observations across 2011-2012), a random split would leak
# future information into training. Instead we split **chronologically**: the last ~20% of days
# (most recent) become the test set, mimicking a real forecasting scenario.
# 

# In[12]:


split_idx = int(len(model_df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")


# ## 6. Preprocessing Pipeline

# In[13]:


preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numerical_features),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
])


# ## 7. Model Building & Comparison

# In[14]:


models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    "XGBoost": XGBRegressor(n_estimators=300, random_state=RANDOM_STATE, verbosity=0)
}

def evaluate(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2

results = []
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline([('preprocess', preprocessor), ('model', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    rmse, mae, r2 = evaluate(y_test, preds)
    results.append({"Model": name, "RMSE": rmse, "MAE": mae, "R2": r2})
    fitted_pipelines[name] = pipe

results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
results_df


# In[15]:


fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, metric in zip(axes, ['RMSE', 'MAE', 'R2']):
    sns.barplot(data=results_df, x='Model', y=metric, ax=ax, palette='viridis')
    ax.set_title(f"Model Comparison — {metric}")
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()


# ## 8. Hyperparameter Tuning
# 
# We tune the best-performing tree-based model further using `GridSearchCV` with time-series-aware
# cross-validation (`TimeSeriesSplit`) to avoid look-ahead bias.
# 

# In[16]:


from sklearn.model_selection import TimeSeriesSplit

best_model_name = results_df.iloc[0]['Model']
print("Best baseline model:", best_model_name)

tscv = TimeSeriesSplit(n_splits=5)

param_grid = {
    "Random Forest": {
        'model__n_estimators': [200, 300, 500],
        'model__max_depth': [None, 8, 12],
        'model__min_samples_split': [2, 5],
        'model__min_samples_leaf': [1, 2]
    },
    "Gradient Boosting": {
        'model__n_estimators': [200, 300, 500],
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__max_depth': [2, 3, 4]
    },
    "XGBoost": {
        'model__n_estimators': [200, 300, 500],
        'model__learning_rate': [0.01, 0.05, 0.1],
        'model__max_depth': [3, 4, 6],
        'model__subsample': [0.8, 1.0]
    }
}

if best_model_name in param_grid:
    base_pipe = Pipeline([('preprocess', preprocessor), ('model', models[best_model_name])])
    grid = GridSearchCV(base_pipe, param_grid[best_model_name],
                         scoring='neg_root_mean_squared_error', cv=tscv, n_jobs=-1)
    grid.fit(X_train, y_train)
    tuned_model = grid.best_estimator_
    print("Best params:", grid.best_params_)
else:
    tuned_model = fitted_pipelines[best_model_name]
    print("Using baseline pipeline (linear model — limited tuning benefit).")


# In[17]:


tuned_preds = tuned_model.predict(X_test)
rmse, mae, r2 = evaluate(y_test, tuned_preds)

print(f"Tuned {best_model_name} Performance")
print(f"RMSE: {rmse:.2f}")
print(f"MAE:  {mae:.2f}")
print(f"R2:   {r2:.4f}")

results_df.loc[len(results_df)] = [f"{best_model_name} (Tuned)", rmse, mae, r2]
results_df = results_df.sort_values("RMSE").reset_index(drop=True)
results_df


# ## 9. Model Evaluation — Visual Diagnostics

# In[18]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_test, tuned_preds, alpha=0.6, color='teal')
lims = [min(y_test.min(), tuned_preds.min()), max(y_test.max(), tuned_preds.max())]
axes[0].plot(lims, lims, 'r--', label='Perfect Prediction')
axes[0].set_xlabel("Actual Count")
axes[0].set_ylabel("Predicted Count")
axes[0].set_title(f"Actual vs Predicted — {best_model_name} (Tuned)")
axes[0].legend()

residuals = y_test.values - tuned_preds
sns.histplot(residuals, kde=True, ax=axes[1], color='purple')
axes[1].axvline(0, color='red', linestyle='--')
axes[1].set_title("Residual Distribution")
axes[1].set_xlabel("Residual (Actual - Predicted)")

plt.tight_layout()
plt.show()


# In[19]:


plt.figure(figsize=(12, 5))
test_dates = df['dteday'].iloc[split_idx:]
plt.plot(test_dates.values, y_test.values, label='Actual', marker='o', markersize=3)
plt.plot(test_dates.values, tuned_preds, label='Predicted', marker='x', markersize=3)
plt.title(f"Actual vs Predicted Rental Count Over Time (Test Set) — {best_model_name}")
plt.xlabel("Date")
plt.ylabel("Rental Count")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# ## 10. Feature Importance

# In[20]:


try:
    ohe_columns = tuned_model.named_steps['preprocess'].named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_feature_names = numerical_features + list(ohe_columns)
    importances = tuned_model.named_steps['model'].feature_importances_

    fi_df = pd.DataFrame({'feature': all_feature_names, 'importance': importances})
    fi_df = fi_df.sort_values('importance', ascending=False).head(15)

    plt.figure(figsize=(9, 7))
    sns.barplot(data=fi_df, x='importance', y='feature', palette='mako')
    plt.title(f"Top 15 Feature Importances — {best_model_name}")
    plt.tight_layout()
    plt.show()
except AttributeError:
    print(f"{best_model_name} does not expose feature_importances_ (likely a linear model).")


# ## 11. Conclusion
# 
# - On this dataset, the model comparison (chronological train/test split) produced these results:
# 
# | Model | RMSE | MAE | R2 |
# |---|---|---|---|
# | **Ridge Regression** | **1094.4** | **814.5** | **0.659** |
# | Linear Regression | 1103.7 | 804.5 | 0.653 |
# | Gradient Boosting | 1187.5 | 1025.0 | 0.599 |
# | Random Forest | 1329.3 | 1109.9 | 0.497 |
# | XGBoost | 1370.0 | 1110.9 | 0.466 |
# 
# - Interestingly, the **regularized linear model (Ridge) edged out the tree-based ensembles** on
#   this particular chronological split. This is a realistic and instructive outcome: with only
#   ~584 training rows (one full year), tree ensembles have limited data to learn robust
#   non-linear splits and tend to overfit, while a linear model captures the dominant
#   **trend (`yr`) + seasonality (`season`, `mnth`) + temperature** relationship very efficiently.
# - This highlights an important ML lesson: **more complex models are not always better**,
#   especially on small, low-noise datasets — always compare against a simple baseline.
# - The most influential features across models are consistently **year** (2011→2012 ridership
#   growth), **temperature**, **season**, and **weather situation**.
# - **Next steps for improvement:**
#   - Use the hourly (`hour.csv`) dataset (17,379 rows) for a much larger training set, where
#     tree-based/boosting models are more likely to outperform linear baselines.
#   - Add lag features (e.g., rentals from the previous day/week) and rolling averages.
#   - Try a simple neural network (LSTM) suited to the underlying time-series structure.
#   - Deploy the tuned model behind a simple API/web app for real-time demand prediction.
# 
