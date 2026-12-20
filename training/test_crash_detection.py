import sys
from pathlib import Path

# Add project root to Python import path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.crash_detection import CrashDetection

print("=" * 50)
print("SMARTCRASH AI - CRASH DETECTION TEST")
print("=" * 50)

df = pd.read_csv(ROOT / "data/processed/crash_features.csv")

sample = df[df["label"] == 0].iloc[0]

sensor_features = sample.drop(
    ["label", "event_id"]
).to_dict()

detector = CrashDetection()

result = detector.predict(sensor_features)

print("\nActual class: CRASH")
print("\nAI Prediction:", result["prediction"])
print("Class ID:", result["class_id"])

print("\nPrediction probabilities:")
for label, probability in result["probabilities"].items():
    print(f"{label}: {probability * 100:.2f}%")

print("\nCRASH DETECTION TEST COMPLETED!")
