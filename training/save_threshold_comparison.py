import json
from pathlib import Path

report = {
    "test_records": 20694,
    "threshold": 0.61,
    "threshold_status": "experimental_validation_selected",
    "v2": {
        "accuracy": 0.790953899681067,
        "crash_precision": 0.90,
        "crash_recall": 0.95,
        "crash_f1": 0.92,
        "normal_false_crash_rate": 0.01840,
        "confusion_matrix": [
            [3207, 113, 71],
            [85, 2532, 503],
            [261, 3293, 10629]
        ]
    },
    "v3": {
        "accuracy": 0.7912921619793177,
        "crash_precision": 0.90,
        "crash_recall": 0.95,
        "crash_f1": 0.92,
        "normal_false_crash_rate": 0.01826,
        "confusion_matrix": [
            [3217, 108, 66],
            [91, 2537, 492],
            [259, 3303, 10621]
        ]
    },
    "conclusion": "V3 marginally outperformed V2 at the same threshold. The improvement is small and does not establish a meaningful performance advantage.",
    "note": "Class metrics are rounded as printed by the evaluation script. Both models were tested on the same held-out records."
}

path = Path("reports/v2_v3_threshold_comparison.json")
path.parent.mkdir(parents=True, exist_ok=True)

with open(path, "w") as f:
    json.dump(report, f, indent=4)

print("THRESHOLD COMPARISON REPORT SAVED!")
print("Location:", path)
