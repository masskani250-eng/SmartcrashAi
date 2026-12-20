import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/crash_features.csv")

df["gyro_magnitude_mean"] = np.sqrt(
    df["gyro_x_mean"]**2 +
    df["gyro_y_mean"]**2 +
    df["gyro_z_mean"]**2
)

print("=" * 55)
print("SMARTCRASH AI - GYROSCOPE OUTLIER ANALYSIS")
print("=" * 55)

print("\nGyroscope magnitude statistics by class:")

print(
    df.groupby("label")["gyro_magnitude_mean"]
    .describe()
    .round(4)
)

print("\nRecords above gyroscope magnitude thresholds:")

for threshold in [10, 50, 100, 500, 1000]:
    count = (df["gyro_magnitude_mean"] > threshold).sum()
    print(f"Above {threshold}: {count}")

print("\nLargest 10 gyroscope magnitude records:")

print(
    df.nlargest(10, "gyro_magnitude_mean")[
        ["event_id", "label", "gyro_x_mean",
         "gyro_y_mean", "gyro_z_mean",
         "gyro_magnitude_mean"]
    ].to_string(index=False)
)

print("\nOUTLIER ANALYSIS COMPLETED!")
