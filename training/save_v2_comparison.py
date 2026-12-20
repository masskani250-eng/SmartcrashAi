import json
from pathlib import Path

report = {
    "test_records": 20694,
    "models": {
        "original": {
            "accuracy": 0.7883444477
        },
        "experimental": {
            "accuracy": 0.7894075577
        },
        "v2": {
            "accuracy": 0.7889726491,
            "crash_recall": 0.97,
            "near_miss_recall": 0.80,
            "normal_recall": 0.74,
            "macro_f1": 0.77
        }
    },
    "v2_confusion_matrix": [
        [3281, 63, 47],
        [126, 2499, 495],
        [390, 3246, 10547]
    ],
    "conclusion": "V2 did not meaningfully improve performance over the experimental model.",
    "note": "Class metrics are rounded. All models use the same held-out test split."
}

path = Path("reports/model_v2_comparison.json")
path.parent.mkdir(parents=True, exist_ok=True)

with open(path, "w") as f:
    json.dump(report, f, indent=4)

print("V2 COMPARISON REPORT SAVED!")
print(path)
