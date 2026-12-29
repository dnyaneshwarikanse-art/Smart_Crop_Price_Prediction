
import pandas as pd
import joblib

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load datasets
train_df = pd.read_csv("data/train_data.csv")
test_df = pd.read_csv("data/test_data.csv")

# Features
features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "Previous_Day_Price",
    "Previous_Week_Price",
    "7_Day_Average"
]

X_train = train_df[features]
y_train = train_df["Modal_Price"]

X_test = test_df[features]
y_test = test_df["Modal_Price"]

# Define models
models = {
    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42
    )
}

results = []
best_model = None
best_score = float("-inf")
best_name = ""

# Train and compare models
for name, model in models.items():

    print(f"\nTraining {name} Model...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2_Score": round(r2, 4)
    })

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    if r2 > best_score:
        best_score = r2
        best_model = model
        best_name = name

# Save comparison report
results_df = pd.DataFrame(results)
results_df.to_csv("reports/model_comparison.csv", index=False)

print("\nMODEL COMPARISON RESULTS")
print(results_df)

print("\nBest Model:", best_name)
print("Best R2 Score:", round(best_score, 4))

# Save best model
joblib.dump(best_model, "models/best_model.pkl")

print("\nBest Model Saved Successfully!")
