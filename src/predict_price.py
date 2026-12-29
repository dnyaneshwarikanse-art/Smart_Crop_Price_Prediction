import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Input data for prediction
input_data = pd.DataFrame({
    "Year": [2027],
    "Month": [1],
    "Day": [15],
    "DayOfWeek": [4],
    "Previous_Day_Price": [2000],
    "Previous_Week_Price": [1950],
    "7_Day_Average": [1980]
})

# Predict onion price
predicted_price = model.predict(input_data)

print("================================")
print(" SMART ONION PRICE PREDICTION")
print("================================")

print("Prediction Date: 15-01-2027")
print("Predicted Modal Price: ₹", round(predicted_price[0], 2))

print("================================")