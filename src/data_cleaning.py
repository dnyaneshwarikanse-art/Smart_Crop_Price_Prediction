
import pandas as pd

# Load Onion Dataset
df = pd.read_csv("data/onion_prices_pune.csv")

print("Original Dataset Shape:", df.shape)

# Correct Date Conversion
df["Arrival_Date"] = pd.to_datetime(
    df["Arrival_Date"],
    format="%Y-%m-%d",
    errors="coerce"
)

# Remove duplicate records
df = df.drop_duplicates()

# Remove invalid dates
df = df.dropna(subset=["Arrival_Date"])

# Remove invalid prices
df = df[
    (df["Min_Price"] > 0) &
    (df["Max_Price"] > 0) &
    (df["Modal_Price"] > 0)
]

# Validate Modal Price
df = df[
    (df["Modal_Price"] >= df["Min_Price"]) &
    (df["Modal_Price"] <= df["Max_Price"])
]

df = df.sort_values("Arrival_Date")

# Save Cleaned Dataset
df.to_csv(
    "data/onion_prices_pune_cleaned.csv",
    index=False
)

print("\nCleaned Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Cleaning Completed Successfully!")
