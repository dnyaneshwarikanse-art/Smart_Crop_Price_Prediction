import pandas as pd

# Load Onion Dataset
df = pd.read_csv("data/onion_prices_pune.csv")

print("ONION DATASET INSPECTION")

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# First 5 Records
print("\nFirst 5 Records:")
print(df.head())

# Date Range
df["Arrival_Date"] = pd.to_datetime(
    df["Arrival_Date"],
    dayfirst=True,
    errors="coerce"
)

print("\nDate Range:")
print("Start Date:", df["Arrival_Date"].min())
print("End Date:", df["Arrival_Date"].max())

# Unique Markets
print("\nTotal Unique Markets:")
print(df["Market"].nunique())

# Unique Varieties
print("\nUnique Varieties:")
print(df["Variety"].unique())

# Duplicate Records
print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nInspection Completed Successfully!")