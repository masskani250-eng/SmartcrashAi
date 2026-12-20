import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crash_detection_v2 import CrashDetectionV2

df = pd.read_csv("data/processed/crash_features_v2.csv")

detector = CrashDetectionV2()

labels = {
    0: "CRASH",
    1: "NEAR MISS",
    2: "NORMAL DRIVING"
}

print("=" * 65)
print("SMARTCRASH AI - V2 THREE-CLASS TEST")
print("=" * 65)

for class_id, class_name in labels.items():

    sample = df[df["label"] == class_id].iloc[0]

    sensor_features = sample.drop(
        ["label", "event_id"]
    ).to_dict()

    result = detector.predict(sensor_features)

    print("\nActual:", class_name)
    print("Predicted:", result["prediction"])
    print("Probabilities:", result["probabilities"])
    print("Correct:", result["class_id"] == class_id)

print("\nTHREE-CLASS TEST COMPLETED")
