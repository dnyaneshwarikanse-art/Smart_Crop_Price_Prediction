
import pandas as pd

# Load Cleaned Dataset
df = pd.read_csv("data/onion_prices_pune_cleaned.csv")

# Convert Date
df["Arrival_Date"] = pd.to_datetime(
    df["Arrival_Date"], errors="coerce"
)

# Remove invalid records
df = df.dropna(
    subset=["Arrival_Date", "Modal_Price", "Market"]
)

# Sort Dataset
df = df.sort_values(
    ["Market", "Arrival_Date"]
).reset_index(drop=True)

# Date Features
df["Year"] = df["Arrival_Date"].dt.year
df["Month"] = df["Arrival_Date"].dt.month
df["Day"] = df["Arrival_Date"].dt.day
df["DayOfWeek"] = df["Arrival_Date"].dt.day_of_week

# Previous available record price
df["Previous_Day_Price"] = (
    df.groupby("Market")["Modal_Price"].shift(1)
)

# Previous 7 available records price
df["Previous_Week_Price"] = (
    df.groupby("Market")["Modal_Price"].shift(7)
)

# Previous 7 records average
df["7_Day_Average"] = (
    df.groupby("Market")["Modal_Price"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

# Remove missing values
df = df.dropna().reset_index(drop=True)

# Save Feature Dataset
df.to_csv("data/onion_features.csv", index=False)

print("Improved Feature Engineering Completed!")
print("Dataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Features:", df.columns.tolist())
