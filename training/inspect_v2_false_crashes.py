import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crash_detection_v2 import CrashDetectionV2

df = pd.read_csv("data/processed/crash_features_v2.csv")

X = df.drop(columns=["label", "event_id"])

detector = CrashDetectionV2()

data = pd.get_dummies(
    X,
    columns=["vehiclesize"],
    dtype=int
)

data = data.reindex(
    columns=detector.feature_columns,
    fill_value=0
)

probabilities = detector.model.predict_proba(data)

df["crash_probability"] = probabilities[:, 0]

false_crashes = df[
    (df["label"] == 2) &
    (df["crash_probability"] >= detector.crash_threshold)
].copy()

false_crashes = false_crashes.sort_values(
    "crash_probability",
    ascending=False
)

print("=" * 65)
print("V2 FALSE CRASH PREDICTION ANALYSIS")
print("=" * 65)

print("False crash records:", len(false_crashes))

print("\nHighest crash probability normal-driving records:")

columns = [
    "event_id",
    "crash_probability",
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability",
    "speed_mean"
]

print(false_crashes[columns].head(15).to_string(index=False))

false_crashes.to_csv(
    "reports/v2_false_crash_predictions.csv",
    index=False
)

print("\nSaved to reports/v2_false_crash_predictions.csv")
