
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load Best Model
model = joblib.load("models/best_model.pkl")

# Feature names
features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "Previous_Day_Price",
    "Previous_Week_Price",
    "7_Day_Average"
]

# Get Feature Importance
importance = model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Display Results
print("\nFEATURE IMPORTANCE ANALYSIS")
print(importance_df)

# Save CSV
importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Create Graph
plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Best Model - Feature Importance")
plt.gca().invert_yaxis()
plt.grid(axis="x")

plt.tight_layout()

plt.savefig(
    "reports/feature_importance.png",
    dpi=300
)

plt.show()

print("\nFeature Importance Analysis Completed!")
