import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/crash_features_experimental.csv")

# Approximate acceleration magnitude from axis means
df["acc_magnitude_mean"] = np.sqrt(
    df["acc_x_mean"]**2 +
    df["acc_y_mean"]**2 +
    df["acc_z_mean"]**2
)

# Approximate gyroscope magnitude from axis means
df["gyro_magnitude_mean"] = np.sqrt(
    df["gyro_x_mean"]**2 +
    df["gyro_y_mean"]**2 +
    df["gyro_z_mean"]**2
)

# Combined acceleration variability
df["acc_variability"] = np.sqrt(
    df["acc_x_std"]**2 +
    df["acc_y_std"]**2 +
    df["acc_z_std"]**2
)

# Combined gyroscope variability
df["gyro_variability"] = np.sqrt(
    df["gyro_x_std"]**2 +
    df["gyro_y_std"]**2 +
    df["gyro_z_std"]**2
)

# Save separate feature dataset
df.to_csv(
    "data/processed/crash_features_v2.csv",
    index=False
)

print("NEW FEATURE DATASET CREATED!")
print("Records:", len(df))
print("Total columns:", len(df.columns))
print("\nNew features:")
print([
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability"
])
print("\nSaved: data/processed/crash_features_v2.csv")
