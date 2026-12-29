
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load test dataset
test_df = pd.read_csv("data/test_data.csv")

features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "Previous_Day_Price",
    "Previous_Week_Price",
    "7_Day_Average"
]

X_test = test_df[features]
y_test = test_df["Modal_Price"]

# Load Best Model
model = joblib.load("models/best_model.pkl")

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("======================================")
print(" FINAL MODEL VALIDATION")
print("======================================")
print("Model: Random Forest Regressor")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))
print("======================================")

# Save results
results = pd.DataFrame({
    "Actual_Price": y_test,
    "Predicted_Price": predictions
})

results.to_csv(
    "reports/final_validation_results.csv",
    index=False
)

print("Validation Results Saved Successfully!")
