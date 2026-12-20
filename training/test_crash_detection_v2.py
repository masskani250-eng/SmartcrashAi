import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crash_detection_v2 import CrashDetectionV2

data_path = Path("data/processed/crash_features_v2.csv")

df = pd.read_csv(data_path)

# Select the first crash record for a basic integration test
sample = df[df["label"] == 0].iloc[0]

sensor_features = sample.drop(
    ["label", "event_id"]
).to_dict()

detector = CrashDetectionV2()

result = detector.predict(sensor_features)

print("=" * 50)
print("SMARTCRASH AI - V2 INTEGRATION TEST")
print("=" * 50)
print("Actual class: CRASH")
print("Predicted class:", result["prediction"])
print("Class ID:", result["class_id"])
print("Crash threshold:", result["crash_threshold"])
print("Probabilities:", result["probabilities"])
print("Model version:", result["model_version"])
print("Status:", result["status"])
