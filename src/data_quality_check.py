
import pandas as pd

# Load original onion dataset
df = pd.read_csv("data/onion_prices_pune.csv")

print("========== DATA QUALITY CHECK ==========")

print("\nOriginal Dataset Shape:")
print(df.shape)

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check invalid prices
print("\nInvalid Price Records:")
invalid_prices = df[
    (df["Min_Price"] <= 0) |
    (df["Max_Price"] <= 0) |
    (df["Modal_Price"] <= 0)
]
print(len(invalid_prices))

# Check Modal Price outside Min-Max range
print("\nModal Price Outside Min-Max Range:")
invalid_modal = df[
    (df["Modal_Price"] < df["Min_Price"]) |
    (df["Modal_Price"] > df["Max_Price"])
]
print(len(invalid_modal))

print("\n========== CHECK COMPLETED ==========")
