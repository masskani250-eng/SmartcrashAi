import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.crash_detection import CrashDetection
from sklearn.metrics import confusion_matrix, classification_report

df = pd.read_csv(ROOT / "data/processed/crash_features.csv")

X = df.drop(columns=["label", "event_id"])
y = df["label"]

X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)

detector = CrashDetection()

X = X.reindex(
    columns=detector.feature_columns,
    fill_value=0
)

predictions = detector.model.predict(X)

print("\nFULL DATASET PREDICTION ANALYSIS")
print("=" * 55)

print("\nConfusion matrix:")
print(confusion_matrix(y, predictions))

print("\nClassification report:")
print(classification_report(
    y,
    predictions,
    target_names=["Crash", "Near Miss", "Normal Driving"]
))

normal_mask = y == 2
false_crashes = ((predictions == 0) & normal_mask).sum()

print("\nNormal driving records:", normal_mask.sum())
print("Incorrectly predicted as crashes:", false_crashes)
print(
    "False crash prediction percentage:",
    round(false_crashes / normal_mask.sum() * 100, 2), "%"
)

print("\nANALYSIS COMPLETED!")
