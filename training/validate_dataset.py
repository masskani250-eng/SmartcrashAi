import pandas as pd
from pathlib import Path

file = Path("data/processed/crash_features.csv")

print("=" * 50)
print("SMARTCRASH AI - DATASET VALIDATION")
print("=" * 50)

if not file.exists():
    raise FileNotFoundError("Processed dataset not found!")

df = pd.read_csv(file)

print("\nDataset shape:", df.shape)

print("\nMissing values:", df.isnull().sum().sum())

print("\nClass distribution:")
print(df["label"].value_counts().sort_index())

print("\nFeature columns:")
print(list(df.columns))

print("\nFirst five records:")
print(df.head())

print("\nDATASET VALIDATION COMPLETED!")
