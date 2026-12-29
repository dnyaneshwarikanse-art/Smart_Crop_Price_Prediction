import pandas as pd

# Load Cleaned Dataset
df = pd.read_csv("data/onion_prices_pune_cleaned.csv")

print("ONION PRICE DATA ANALYSIS")

# Basic Statistics
print("\nPrice Statistics:")
print(df[["Min_Price", "Max_Price", "Modal_Price"]].describe())

# Market-wise Records
print("\nMarket-wise Records:")
print(df["Market"].value_counts())

# Variety-wise Records
print("\nVariety-wise Records:")
print(df["Variety"].value_counts())

# Year-wise Records
df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"])

print("\nYear-wise Records:")
print(df["Arrival_Date"].dt.year.value_counts().sort_index())

# Monthly Average Price
df["Month"] = df["Arrival_Date"].dt.to_period("M")

monthly_price = df.groupby("Month")["Modal_Price"].mean()

print("\nMonthly Average Onion Price:")
print(monthly_price)

# Save Monthly Report
monthly_price.to_csv("reports/monthly_onion_price.csv")

print("\nEDA Analysis Completed Successfully!")