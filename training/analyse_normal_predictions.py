import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.crash_detection import CrashDetection

df = pd.read_csv(ROOT / "data/processed/crash_features.csv")
detector = CrashDetection()

print("\nNORMAL DRIVING - PREDICTION ANALYSIS")
print("=" * 55)

normal_samples = df[df["label"] == 2].head(10)

for index, (_, sample) in enumerate(normal_samples.iterrows(), 1):

    features = sample.drop(["label", "event_id"]).to_dict()
    result = detector.predict(features)

    print(f"\nSample {index}")
    print("Actual: NORMAL DRIVING")
    print("Predicted:", result["prediction"])

    for label, probability in result["probabilities"].items():
        print(f"{label}: {probability * 100:.2f}%")

print("\nANALYSIS COMPLETED!")
