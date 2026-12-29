import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load datasets
train_df = pd.read_csv("data/train_data.csv")
test_df = pd.read_csv("data/test_data.csv")

# Features
features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "Previous_Day_Price",
    "Previous_Week_Price",
    "7_Day_Average"
]

X_train = train_df[features]
y_train = train_df["Modal_Price"]

X_test = test_df[features]
y_test = test_df["Modal_Price"]

# Create Random Forest Model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

# Train Model
print("Training Random Forest Model...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n================================")
print("RANDOM FOREST MODEL PERFORMANCE")
print("================================")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Save Model
joblib.dump(model, "models/random_forest_model.pkl")

print("\nModel Saved Successfully!")
print("================================")