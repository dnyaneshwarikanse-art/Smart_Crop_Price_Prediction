import pandas as pd

df = pd.read_csv("data/onion_prices_pune.csv")

print("Original Records:", len(df))

# Convert mixed date formats
df["Arrival_Date"] = pd.to_datetime(
    df["Arrival_Date"],
    format="mixed",
    errors="coerce"
)

print("\nValid Dates:", df["Arrival_Date"].notna().sum())
print("Invalid Dates:", df["Arrival_Date"].isna().sum())

print("\nDate Examples:")
print(df["Arrival_Date"].head(10))

print("\nDate Conversion Check Completed!")