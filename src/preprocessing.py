import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/processed/ai4i_processed.csv")

# Separate input and output
X = df.drop(columns=[
    "Machine failure",
    "TWF", "HDF", "PWF", "OSF", "RNF"
])

y = df["Machine failure"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display results
print("DATASET SPLITTING COMPLETED!")

print("\nTraining Input:", X_train.shape)
print("Testing Input:", X_test.shape)

print("\nTraining Output:", y_train.shape)
print("Testing Output:", y_test.shape)

print("\nTraining Failure Distribution:")
print(y_train.value_counts())

print("\nTesting Failure Distribution:")
print(y_test.value_counts())
