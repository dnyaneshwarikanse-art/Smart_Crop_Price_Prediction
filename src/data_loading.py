
import pandas as pd

# Load Pune Market Dataset
file_path = "data/pune_market_prices_all_commodities.csv"

df = pd.read_csv(file_path)

print("PUNE MARKET DATASET LOADED SUCCESSFULLY!")

# Display first 5 records
print("\nFirst 5 Records:")
print(df.head())

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Column Names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset Information
print("\nDataset Information:")
df.info()

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())
