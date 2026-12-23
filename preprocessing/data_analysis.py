import pandas as pd
import os

# 1. Dataset location
DATA_PATH = "data/raw/veremi_extension_simple.csv"

# 2. Load dataset
print("Loading VeReMi dataset...")

df = pd.read_csv(DATA_PATH)

# 3. Basic information
print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# 4. Column names
print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# 5. Data types and non-null counts
print("\n========== DATASET INFORMATION ==========")
df.info()

# 6. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 7. Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

# 8. Unique vehicle identifiers
print("\n========== UNIQUE VEHICLES ==========")

for col in ["sender", "senderPseudo"]:
    if col in df.columns:
        print(f"{col}: {df[col].nunique()}")

# 9. Check 3D columns
print("\n========== 3D COLUMN ANALYSIS ==========")

for col in ["posz", "spdz", "aclz", "hedz"]:
    if col in df.columns:
        print(f"\n{col}")
        print("Unique values:", df[col].nunique())
        print("All zeros:", (df[col] == 0).all())

# 10. Dataset completed
print("\nEDA completed successfully!")

# 11. Attack label analysis

print("\n========== CLASS DISTRIBUTION ==========")
print(df["class"].value_counts(dropna=False))

print("\n========== ATTACK DISTRIBUTION ==========")
print(df["Attack"].value_counts(dropna=False))

print("\n========== ATTACK TYPE DISTRIBUTION ==========")
print(df["Attack_type"].value_counts(dropna=False))

# 12. Unique label combinations

print("\n========== LABEL COMBINATIONS ==========")

print(
    df.groupby(["class", "Attack", "Attack_type"])
      .size()
      .reset_index(name="count")
      .to_string(index=False)
)