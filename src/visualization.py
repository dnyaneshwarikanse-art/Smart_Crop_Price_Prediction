import pandas as pd
import matplotlib.pyplot as plt
import os

# Load Cleaned Dataset
df = pd.read_csv("data/onion_prices_pune_cleaned.csv")

df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"])

# Create reports folder if not exists
os.makedirs("reports", exist_ok=True)

# 1. Year-wise Average Price
df["Year"] = df["Arrival_Date"].dt.year

yearly_price = df.groupby("Year")["Modal_Price"].mean()

plt.figure(figsize=(12, 6))
yearly_price.plot(kind="line", marker="o")
plt.title("Year-wise Average Onion Price")
plt.xlabel("Year")
plt.ylabel("Average Modal Price (₹)")
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/yearly_onion_price.png")
plt.show()

# 2. Monthly Price Trend
df["Month"] = df["Arrival_Date"].dt.to_period("M")

monthly_price = df.groupby("Month")["Modal_Price"].mean()

plt.figure(figsize=(14, 6))
monthly_price.plot()
plt.title("Monthly Onion Price Trend")
plt.xlabel("Month")
plt.ylabel("Average Modal Price (₹)")
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/monthly_onion_price.png")
plt.show()

# 3. Market-wise Average Price
market_price = df.groupby("Market")["Modal_Price"].mean().sort_values()

plt.figure(figsize=(12, 8))
market_price.plot(kind="barh")
plt.title("Market-wise Average Onion Price")
plt.xlabel("Average Modal Price (₹)")
plt.ylabel("Market")
plt.tight_layout()
plt.savefig("reports/market_onion_price.png")
plt.show()

print("All Visualizations Saved Successfully!")