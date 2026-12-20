import pandas as pd

df = pd.read_csv("data/processed/crash_features.csv")

mask = df["gyro_z_mean"] == 2000.0

cleaned = df[~mask].copy()

cleaned.to_csv(
    "data/processed/crash_features_experimental.csv",
    index=False
)

print("NEW CSV CREATED SUCCESSFULLY!")
print("Original records:", len(df))
print("Excluded records:", mask.sum())
print("Experimental records:", len(cleaned))
