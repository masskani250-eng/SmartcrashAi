import pandas as pd

df = pd.read_csv("data/processed/crash_features.csv")

print("=" * 50)
print("SMARTCRASH AI - EVENT ID ANALYSIS")
print("=" * 50)

print("\nTotal records:", len(df))
print("Unique event IDs:", df["event_id"].nunique())
print("Duplicate event IDs:", df["event_id"].duplicated().sum())

print("\nRecords per event ID:")
print(df["event_id"].value_counts().describe())

print("\nEvent ID analysis completed!")
