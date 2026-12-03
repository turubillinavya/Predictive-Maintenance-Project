import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
df = pd.read_csv("data/processed/ai4i_processed.csv")

X = df.drop(columns=[
    "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"
])

y = df["Machine failure"]

# Separate test data
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20,
    random_state=42, stratify=y
)

# Split remaining data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25,
    random_state=42, stratify=y_temp
)

# Train model on training data
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training model...")
model.fit(X_train, y_train)

# Select threshold using validation data
val_probabilities = model.predict_proba(X_val)[:, 1]

best_threshold = 0.30
best_f1 = -1

for threshold in np.arange(0.10, 0.61, 0.05):
    val_predictions = (val_probabilities >= threshold).astype(int)

    recall = recall_score(
        y_val, val_predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    if recall >= 0.85 and f1 > best_f1:
        best_f1 = f1
        best_threshold = float(threshold)

print("\nSelected threshold:", best_threshold)

# Retrain using training + validation data
final_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

final_model.fit(X_temp, y_temp)

# Evaluate on unseen test data
test_probabilities = final_model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL TEST RESULTS")
print("------------------")
print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Precision:", precision_score(y_test, test_predictions))
print("Recall:", recall_score(y_test, test_predictions))
print("F1 Score:", f1_score(y_test, test_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

# Save final model
joblib.dump(
    {
        "model": final_model,
        "threshold": best_threshold,
        "features": X.columns.tolist()
    },
    "models/final_model.pkl"
)

print("\nFINAL MODEL SAVED SUCCESSFULLY!")
