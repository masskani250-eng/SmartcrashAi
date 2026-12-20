import pandas as pd

df = pd.read_csv("data/processed/crash_features_v2.csv")

target_ids = [1553155, 2074659, 860253, 851346, 1050737]

features = [
    "acc_x_min",
    "acc_y_min",
    "acc_z_min",
    "acc_x_std",
    "acc_y_std",
    "acc_z_std",
    "gyro_x_std",
    "gyro_y_std",
    "gyro_z_std",
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability",
    "speed_mean",
    "speed_std"
]

print("=" * 65)
print("SMARTCRASH AI - SENSOR FEATURE COMPARISON")
print("=" * 65)

print("\nCLASS AVERAGES:")
print(
    df.groupby("label")[features]
    .mean()
    .round(3)
    .to_string()
)

print("\nFIVE FALSE CRASH RECORDS:")

samples = df[df["event_id"].isin(target_ids)]

print(
    samples[["event_id", "label"] + features]
    .round(3)
    .to_string(index=False)
)

print("\nCOMPARISON COMPLETED")
