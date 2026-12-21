import pandas as pd

INPUT_PATH = "data/processed/features.csv"
OUTPUT_PATH = "data/processed/final_dataset.csv"

df = pd.read_csv(INPUT_PATH)

# Convert labels into binary classification
df["binary_label"] = (
    df["Attack"].map({
        "Normal": 0,
        "Attack": 1,
        "Fault": 1
    })
)

# Check for unmapped labels
if df["binary_label"].isnull().any():
    raise ValueError("Some labels could not be mapped!")

# Remove original label columns from model features
X = df.drop(columns=["Attack", "Attack_type", "class", "binary_label"])

# Add the target label back
final_df = X.copy()
final_df["binary_label"] = df["binary_label"]

final_df.to_csv(OUTPUT_PATH, index=False)

print("Dataset preparation completed!")
print("\nFinal dataset shape:", final_df.shape)

print("\nBinary label distribution:")
print(final_df["binary_label"].value_counts())

print("\nLabel percentages:")
print(final_df["binary_label"].value_counts(normalize=True) * 100)
import pandas as pd

INPUT_PATH = "data/processed/features.csv"
OUTPUT_PATH = "data/processed/final_dataset.csv"

df = pd.read_csv(INPUT_PATH)

# Convert labels into binary classification
df["binary_label"] = (
    df["Attack"].map({
        "Normal": 0,
        "Attack": 1,
        "Fault": 1
    })
)

# Check for unmapped labels
if df["binary_label"].isnull().any():
    raise ValueError("Some labels could not be mapped!")

# Remove original label columns from model features
X = df.drop(columns=["Attack", "Attack_type", "class", "binary_label"])

# Add the target label back
final_df = X.copy()
final_df["binary_label"] = df["binary_label"]

final_df.to_csv(OUTPUT_PATH, index=False)

print("Dataset preparation completed!")
print("\nFinal dataset shape:", final_df.shape)

print("\nBinary label distribution:")
print(final_df["binary_label"].value_counts())

print("\nLabel percentages:")
print(final_df["binary_label"].value_counts(normalize=True) * 100)