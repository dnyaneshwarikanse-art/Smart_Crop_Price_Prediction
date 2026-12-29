
import pandas as pd
import os

# Check available files
print("Files in data folder:")
print(os.listdir("data"))

# Load Dataset
file_path = "data/pune_market_prices_all_commodities.csv"

df = pd.read_csv(file_path)

print("\nOriginal Dataset Shape:", df.shape)

# Extract Onion Records
onion_df = df[
    df["Commodity"].astype(str).str.strip().str.lower() == "onion"
].copy()

# Convert Date
onion_df["Arrival_Date"] = pd.to_datetime(
    onion_df["Arrival_Date"],
    dayfirst=True,
    errors="coerce"
)

# Save Onion Dataset
onion_df.to_csv("data/onion_prices_pune.csv", index=False)

print("\nOnion Dataset Shape:", onion_df.shape)
print("\nOnion Dataset Extracted Successfully!")

