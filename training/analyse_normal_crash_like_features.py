import pandas as pd

df = pd.read_csv("data/processed/crash_features_v2.csv")

normal = df[df["label"] == 2]
crash = df[df["label"] == 0]

checks = {
    "acc_x_min below crash 90th percentile":
        crash["acc_x_min"].quantile(0.90),

    "acc_z_min below crash 90th percentile":
        crash["acc_z_min"].quantile(0.90)
}

print("=" * 65)
print("NORMAL DRIVING - CRASH-LIKE FEATURE INVESTIGATION")
print("=" * 65)

for feature, threshold in checks.items():
    column = feature.split()[0]
    count = (normal[column] <= threshold).sum()

    print("\nFeature:", column)
    print("Crash 90th percentile:", round(threshold, 4))
    print("Normal records below this value:", int(count))
    print(
        "Percentage:",
        round(count / len(normal) * 100, 2),
        "%"
    )

print("\nFive suspicious records:")

target_ids = [1553155, 2074659, 860253, 851346, 1050737]

print(
    normal[normal["event_id"].isin(target_ids)][
        ["event_id", "acc_x_min", "acc_z_min",
         "acc_y_max", "acc_z_max"]
    ].to_string(index=False)
)

print("\nANALYSIS COMPLETED")
