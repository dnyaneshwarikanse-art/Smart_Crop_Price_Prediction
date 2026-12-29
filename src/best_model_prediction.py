import joblib
import pandas as pd

# Load Best Model
model = joblib.load("models/best_model.pkl")

# Input data
input_data = pd.DataFrame({
    "Year": [2027],
    "Month": [1],
    "Day": [15],
    "DayOfWeek": [4],
    "Previous_Day_Price": [2000],
    "Previous_Week_Price": [1950],
    "7_Day_Average": [1980]
})

# Predict Onion Price
predicted_price = model.predict(input_data)

print("====================================")
print(" BEST MODEL - ONION PRICE PREDICTION")
print("====================================")

print("Model: Gradient Boosting Regressor")
print("Prediction Date: 15-01-2027")

print(
    "Predicted Modal Price: ₹",
    round(predicted_price[0], 2)
)

print("====================================")