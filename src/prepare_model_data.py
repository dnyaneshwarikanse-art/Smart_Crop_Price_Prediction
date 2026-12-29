import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/onion_features.csv")

features = [
    "Year", "Month", "Day", "DayOfWeek",
    "Previous_Day_Price", "Previous_Week_Price",
    "7_Day_Average"
]

X = df[features]
y = df["Modal_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

train_data = X_train.copy()
train_data["Modal_Price"] = y_train

test_data = X_test.copy()
test_data["Modal_Price"] = y_test

train_data.to_csv("data/train_data.csv", index=False)
test_data.to_csv("data/test_data.csv", index=False)

print("Dataset Splitting Completed Successfully!")
print("Training Data Shape:", train_data.shape)
print("Testing Data Shape:", test_data.shape)