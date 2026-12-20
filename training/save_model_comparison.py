import json
from pathlib import Path

comparison = {
    "experiment": "Excluding two questionable gyroscope records",
    "test_records": 20694,
    "original_model": {
        "accuracy": 0.7883444477,
        "crash_recall": 0.97,
        "near_miss_recall": 0.80,
        "normal_recall": 0.74
    },
    "experimental_model": {
        "accuracy": 0.7894075577,
        "crash_recall": 0.97,
        "near_miss_recall": 0.80,
        "normal_recall": 0.74
    },
    "accuracy_change_percentage_points": 0.10631,
    "conclusion": "Very small improvement. Keep both models for further evaluation.",
    "note": "Both models evaluated on the same test set. Rounded class metrics are reported."
}

path = Path("reports/model_comparison.json")
path.parent.mkdir(parents=True, exist_ok=True)

with open(path, "w") as f:
    json.dump(comparison, f, indent=4)

print("MODEL COMPARISON REPORT SAVED!")
print(path)
