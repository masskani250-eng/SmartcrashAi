import json
from pathlib import Path

report = {
    "model": "SmartCrash AI - Baseline XGBoost",
    "test_accuracy": 0.7883444477,
    "test_macro_f1": 0.77,
    "test_crash_precision": 0.87,
    "test_crash_recall": 0.97,
    "test_near_miss_precision": 0.43,
    "test_near_miss_recall": 0.80,
    "test_normal_precision": 0.95,
    "test_normal_recall": 0.74,
    "full_dataset_normal_false_crash_count": 2316,
    "full_dataset_normal_records": 94549,
    "full_dataset_normal_false_crash_rate": 0.0245,
    "note": "Full-dataset results are diagnostic, not independent test metrics."
}

output = Path("reports/baseline_model_report.json")
output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w") as file:
    json.dump(report, file, indent=4)

print("Baseline report saved successfully!")
print(output)
