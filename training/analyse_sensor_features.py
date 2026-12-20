import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/crash_features.csv")

# Approximate acceleration magnitude using axis means
df["acc_magnitude_mean"] = np.sqrt(
    df["acc_x_mean"]**2 +
    df["acc_y_mean"]**2 +
    df["acc_z_mean"]**2
)

# Approximate gyroscope magnitude using axis means
df["gyro_magnitude_mean"] = np.sqrt(
    df["gyro_x_mean"]**2 +
    df["gyro_y_mean"]**2 +
    df["gyro_z_mean"]**2
)

print("=" * 55)
print("SMARTCRASH AI - SENSOR FEATURE ANALYSIS")
print("=" * 55)

print("\nAverage acceleration magnitude by class:")
print(df.groupby("label")["acc_magnitude_mean"].mean())

print("\nAverage gyroscope magnitude by class:")
print(df.groupby("label")["gyro_magnitude_mean"].mean())

print("\nAcceleration magnitude summary:")
print(df["acc_magnitude_mean"].describe())

print("\nGyroscope magnitude summary:")
print(df["gyro_magnitude_mean"].describe())

print("\nSENSOR ANALYSIS COMPLETED!")
