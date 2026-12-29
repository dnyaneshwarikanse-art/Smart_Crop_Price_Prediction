
import pandas as pd
import matplotlib.pyplot as plt

# Load validation results
df = pd.read_csv("reports/final_validation_results.csv")

# Display first 10 records
print("ACTUAL VS PREDICTED PRICE")
print(df.head(10))

# Plot graph
plt.figure(figsize=(12, 6))

plt.plot(
    df["Actual_Price"].values[:100],
    label="Actual Price"
)

plt.plot(
    df["Predicted_Price"].values[:100],
    label="Predicted Price"
)

plt.xlabel("Test Records")
plt.ylabel("Modal Price (₹)")
plt.title("Actual vs Predicted Onion Prices")
plt.legend()
plt.grid(True)

plt.tight_layout()

# Save graph
plt.savefig(
    "reports/final_validation_graph.png",
    dpi=300
)

print("\nFinal Validation Graph Saved Successfully!")

plt.show()
