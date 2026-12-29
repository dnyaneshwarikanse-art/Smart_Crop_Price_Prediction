import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load testing dataset
test_df = pd.read_csv("data/test_data.csv")

# Select features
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
y_actual = test_df["Modal_Price"]

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Predict prices
y_predicted = model.predict(X_test)

# Create comparison dataframe
comparison = pd.DataFrame({
    "Actual_Price": y_actual,
    "Predicted_Price": y_predicted
})

# Save comparison
comparison.to_csv(
    "reports/actual_vs_predicted.csv",
    index=False
)

# Display first 10 results
print("Actual vs Predicted Price Comparison")
print(comparison.head(10))

# Calculate metrics
mae = mean_absolute_error(y_actual, y_predicted)
rmse = mean_squared_error(y_actual, y_predicted) ** 0.5
r2 = r2_score(y_actual, y_predicted)

print("\nModel Evaluation Results")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# Plot graph
plt.figure(figsize=(12, 6))

plt.plot(
    y_actual.values[:100],
    label="Actual Price"
)

plt.plot(
    y_predicted[:100],
    label="Predicted Price"
)

plt.title("Actual vs Predicted Onion Prices")
plt.xlabel("Test Records")
plt.ylabel("Modal Price")
plt.legend()
plt.grid(True)

plt.savefig("reports/actual_vs_predicted.png")
plt.show()

print("\nEvaluation Report and Graph Saved Successfully!")