import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/crash_features.csv")

df["gyro_magnitude_mean"] = np.sqrt(
    df["gyro_x_mean"]**2 +
    df["gyro_y_mean"]**2 +
    df["gyro_z_mean"]**2
)

print("=" * 60)
print("SMARTCRASH AI - OUTLIER DISTRIBUTION BY CLASS")
print("=" * 60)

for label, name in {
    0: "CRASH",
    1: "NEAR MISS",
    2: "NORMAL DRIVING"
}.items():

    group = df[df["label"] == label]

    print(f"\n{name}")
    print("Total records:", len(group))

    for threshold in [10, 50, 100, 500, 1000]:
        count = (group["gyro_magnitude_mean"] > threshold).sum()
        print(f"Above {threshold}: {count}")

    print(
        "Maximum magnitude:",
        round(group["gyro_magnitude_mean"].max(), 4)
    )

print("\nOUTLIER DISTRIBUTION COMPLETED!")
