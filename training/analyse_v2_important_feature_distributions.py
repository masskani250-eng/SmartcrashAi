import pandas as pd

df = pd.read_csv("data/processed/crash_features_v2.csv")

target_ids = [1553155, 2074659, 860253, 851346, 1050737]

features = [
    "acc_x_min",
    "acc_z_min",
    "acc_x_std",
    "acc_y_max",
    "acc_z_max",
    "speed_std",
    "gyro_variability"
]

print("=" * 65)
print("V2 - IMPORTANT FEATURE DISTRIBUTION ANALYSIS")
print("=" * 65)

print("\nCLASS FEATURE DISTRIBUTIONS:")

for label, name in [
    (0, "CRASH"),
    (1, "NEAR MISS"),
    (2, "NORMAL DRIVING")
]:
    subset = df[df["label"] == label]

    print("\n", name, "- records:", len(subset))

    print(
        subset[features]
        .quantile([0.10, 0.25, 0.50, 0.75, 0.90])
        .round(3)
        .to_string()
    )

print("\nFIVE FALSE-CRASH RECORDS:")

samples = df[df["event_id"].isin(target_ids)]

print(
    samples[["event_id", "label"] + features]
    .round(3)
    .to_string(index=False)
)

print("\nANALYSIS COMPLETED")
