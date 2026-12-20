import pandas as pd

df = pd.read_csv("data/processed/crash_features_v2.csv")

print("=" * 65)
print("SMARTCRASH AI - UNKNOWN VEHICLE SIZE ANALYSIS")
print("=" * 65)

print("\nRECORD COUNTS BY VEHICLE SIZE AND CLASS")

counts = pd.crosstab(
    df["vehiclesize"],
    df["label"],
    margins=True
)

counts.columns = [
    "Crash", "Near Miss", "Normal Driving", "Total"
]

print(counts)

print("\nUNKNOWN VEHICLE SIZE CLASS PERCENTAGES")

unknown = df[df["vehiclesize"] == "Unknown"]

print(
    (unknown["label"].value_counts(normalize=True)
     .sort_index() * 100).round(2)
)

print("\nANALYSIS COMPLETED")
