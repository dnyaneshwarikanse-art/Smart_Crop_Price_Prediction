import pandas as pd
import matplotlib.pyplot as plt

# Load model comparison results
results_df = pd.read_csv("reports/model_comparison.csv")

print("MODEL COMPARISON RESULTS")
print(results_df)

# Create graph
plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["R2_Score"]
)

plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.title("Model Performance Comparison")
plt.ylim(0, 1)
plt.grid(axis="y")

plt.tight_layout()

# Save graph
plt.savefig("reports/model_comparison.png")

plt.show()

print("\nModel Comparison Graph Saved Successfully!")