import pandas as pd

df = pd.read_csv("data/processed/crash_features_v2.csv")

features = [
    "acc_x_min",
    "acc_z_min",
    "acc_y_max",
    "acc_z_max"
]

print("=" * 65)
print("SMARTCRASH AI - ACCELERATION FEATURE OVERLAP")
print("=" * 65)

for feature in features:

    print("\nFEATURE:", feature)

    for label, name in [
        (0, "CRASH"),
        (2, "NORMAL DRIVING")
    ]:

        values = df.loc[df["label"] == label, feature]

        print(
            name,
            "10th percentile:", round(values.quantile(0.10), 3),
            "median:", round(values.median(), 3),
            "90th percentile:", round(values.quantile(0.90), 3)
        )

print("\nANALYSIS COMPLETED")
