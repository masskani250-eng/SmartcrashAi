import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.crash_detection import CrashDetection

df = pd.read_csv(ROOT / "data/processed/crash_features.csv")
detector = CrashDetection()

labels = {
    0: "CRASH",
    1: "NEAR MISS",
    2: "NORMAL DRIVING"
}

print("\nSMARTCRASH AI - THREE CLASS TEST")
print("=" * 55)

for class_id, class_name in labels.items():

    sample = df[df["label"] == class_id].iloc[0]

    features = sample.drop(
        ["label", "event_id"]
    ).to_dict()

    result = detector.predict(features)

    print(f"\nActual:    {class_name}")
    print(f"Predicted: {result['prediction']}")
    print(f"Result:    {'MATCH' if result['class_id'] == class_id else 'MISMATCH'}")

print("\nTHREE CLASS TEST COMPLETED!")
