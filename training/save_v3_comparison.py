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
            "crash_precision_rounded": 0.86,
            "crash_recall_rounded": 0.97,
            "near_miss_recall_rounded": 0.80,
            "normal_recall_rounded": 0.74,
            "macro_f1_rounded": 0.77
        },
        "v3": {
            "accuracy": 0.7894075577,
            "crash_precision_rounded": 0.87,
            "crash_recall_rounded": 0.97,
            "near_miss_recall_rounded": 0.80,
            "normal_recall_rounded": 0.74,
            "macro_f1_rounded": 0.77
        }
    },
    "v2_confusion_matrix": [
        [3281, 63, 47],
        [126, 2499, 495],
        [390, 3246, 10547]
    ],
    "v3_confusion_matrix": [
        [3285, 64, 42],
        [121, 2511, 488],
        [385, 3258, 10540]
    ],
    "conclusion": (
        "V3 achieved a very small accuracy improvement over V2. "
        "The difference is not sufficient to establish a meaningful improvement."
    ),
    "note": (
        "Both models use the same held-out test records. "
        "Class metrics are rounded. Accuracy values are recorded at full reported precision."
    )
}

path = Path("reports/model_v3_comparison.json")
path.parent.mkdir(parents=True, exist_ok=True)

with open(path, "w") as f:
    json.dump(report, f, indent=4)

print("V3 COMPARISON REPORT SAVED!")
print("Location:", path)
