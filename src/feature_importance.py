import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Feature names
features = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Type_L",
    "Type_M"
]

# Get feature importance
importance = model.feature_importances_

# Create dataframe
df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

df = df.sort_values(by="Importance", ascending=False)

print("FEATURE IMPORTANCE:")
print(df.to_string(index=False))

# Plot graph
plt.figure(figsize=(10, 6))
plt.barh(df["Feature"], df["Importance"])
plt.xlabel("Importance Score")
plt.ylabel("Machine Features")
plt.title("Random Forest - Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()

# Save graph
plt.savefig("reports/feature_importance.png")

print("\nGraph saved in reports/feature_importance.png")
