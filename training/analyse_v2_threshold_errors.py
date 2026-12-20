import sys
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crash_detection_v2 import CrashDetectionV2

df = pd.read_csv("data/processed/crash_features_v2.csv")

X = df.drop(columns=["label", "event_id"])
y = df["label"]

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

predictions = []
for probability in probabilities:
    predicted = int(probability[1:].argmax() + 1)

    if probability[0] >= detector.crash_threshold:
        predicted = 0

    predictions.append(predicted)

print("=" * 60)
print("V2 FULL DATASET DIAGNOSTIC")
print("=" * 60)

print("\nConfusion Matrix:")
print(confusion_matrix(y, predictions))

print("\nClassification Report:")
print(classification_report(
    y,
    predictions,
    target_names=["CRASH", "NEAR MISS", "NORMAL DRIVING"]
))

normal_mask = y == 2
false_crashes = sum(
    (y == 2) & (pd.Series(predictions, index=df.index) == 0)
)

print("\nNormal driving records:", int(normal_mask.sum()))
print("Normal records classified as crash:", int(false_crashes))
print(
    "Normal-to-crash rate:",
    round(false_crashes / normal_mask.sum() * 100, 2),
    "%"
)
