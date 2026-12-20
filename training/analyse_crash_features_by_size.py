import pandas as pd

df = pd.read_csv("data/processed/crash_features_v2.csv")

print("=" * 65)
print("SMARTCRASH AI - CRASH SENSOR FEATURES BY VEHICLE SIZE")
print("=" * 65)

crashes = df[df["label"] == 0]

features = [
    "acc_x_min",
    "acc_z_min",
    "acc_y_max",
    "acc_z_max"
]

for feature in features:
    print("\nFEATURE:", feature)

    result = crashes.groupby("vehiclesize")[feature].agg(
        ["count", "mean", "median", "std"]
    )

    print(result.round(3))

print("\nANALYSIS COMPLETED")
