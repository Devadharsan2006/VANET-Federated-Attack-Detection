import pandas as pd
import os

# Dataset paths
INPUT_PATH = "data/raw/veremi_extension_simple.csv"
OUTPUT_PATH = "data/processed/dev_sample.csv"

# Create output directory
os.makedirs("data/processed", exist_ok=True)

print("Loading dataset...")

df = pd.read_csv(INPUT_PATH)

# Stratified sampling to preserve class distribution
dev_sample = (
    df.groupby("class", group_keys=False)
      .sample(frac=200000 / len(df), random_state=42)
)

# Verify sample
print("\nSample shape:", dev_sample.shape)

print("\nClass distribution:")
print(dev_sample["class"].value_counts().sort_index())

print("\nAttack distribution:")
print(dev_sample["Attack"].value_counts())

# Save sample
dev_sample.to_csv(OUTPUT_PATH, index=False)

print("\nDevelopment sample saved successfully!")
print(OUTPUT_PATH)