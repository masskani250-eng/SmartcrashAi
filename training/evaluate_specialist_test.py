import json
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("=" * 65)
print("SMARTCRASH AI - SPECIALIST FINAL TEST EVALUATION")
print("=" * 65)

original = pd.read_csv("data/processed/crash_features.csv")
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")
df = pd.read_csv("data/processed/crash_features_v2.csv")

with open("config/specialist_thresholds.json", "r") as f:
    threshold_config = json.load(f)

# Recreate original split
train_idx, temp_idx = train_test_split(
    np.arange(len(original)),
    test_size=0.30,
    random_state=42,
    stratify=original["label"]
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=original["label"].iloc[temp_idx]
)

# Map original positions to V3 dataset positions
clean_ids = set(experimental["event_id"])
keep = original["event_id"].isin(clean_ids).to_numpy()
v3_positions = np.where(keep)[0]

position_to_v3 = {
    original_position: v3_position
    for v3_position, original_position in enumerate(v3_positions)
}

test_v3 = np.array([
    position_to_v3[i]
    for i in test_idx
    if i in position_to_v3
])

data = df.iloc[test_v3].reset_index(drop=True)

removed = [
    "label",
    "event_id",
    "vehiclesize",
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability"
]

features = [
    col for col in data.columns if col not in removed
]

results = {}

for size in ["Heavy", "Light", "Medium"]:

    group = data[data["vehiclesize"] == size]

    X = group[features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    y = group["label"].to_numpy()

    model_dir = Path("models") / (
        "crash_detection_" + size.lower()
    )

    model = XGBClassifier()
    model.load_model(
        str(model_dir / "crash_detection_model.json")
    )

    probabilities = model.predict_proba(X)

    threshold_info = threshold_config["models"][size]

    if threshold_info["status"] != "experimental_validation_only":
        print("\nSkipping", size, "- no validated threshold")
        continue

    threshold = threshold_info["threshold"]

    predictions = np.argmax(
        probabilities[:, 1:],
        axis=1
    ) + 1

    predictions[probabilities[:, 0] >= threshold] = 0

    matrix = confusion_matrix(y, predictions, labels=[0, 1, 2])

    crash_precision = precision_score(
        y, predictions, labels=[0],
        average=None, zero_division=0
    )[0]

    crash_recall = recall_score(
        y, predictions, labels=[0],
        average=None, zero_division=0
    )[0]

    crash_f1 = f1_score(
        y, predictions, labels=[0],
        average=None, zero_division=0
    )[0]

    normal_mask = y == 2
    false_crashes = int(np.sum(predictions[normal_mask] == 0))
    normal_count = int(np.sum(normal_mask))

    false_alarm_rate = (
        false_crashes / normal_count
        if normal_count else float("nan")
    )

    results[size] = {
        "threshold": float(threshold),
        "test_records": int(len(group)),
        "accuracy": float(accuracy_score(y, predictions)),
        "crash_precision": float(crash_precision),
        "crash_recall": float(crash_recall),
        "crash_f1": float(crash_f1),
        "normal_false_alarm_rate": float(false_alarm_rate),
        "confusion_matrix": matrix.tolist()
    }

    print("\n" + "-" * 55)
    print("VEHICLE SIZE:", size)
    print("Threshold:", threshold)
    print("Test records:", len(group))
    print("Accuracy:", round(results[size]["accuracy"], 4))
    print("Crash precision:", round(crash_precision, 4))
    print("Crash recall:", round(crash_recall, 4))
    print("Crash F1:", round(crash_f1, 4))
    print("Normal false alarm rate:", round(false_alarm_rate, 4))
    print("Confusion matrix:")
    print(matrix)

output = {
    "evaluation": "untouched held-out test set",
    "threshold_source": "validation set",
    "models": results,
    "note": "Thresholds were selected before test evaluation and were not adjusted using test results."
}

output_path = Path("reports/specialist_final_test.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump(output, f, indent=4)

print("\nReport saved:", output_path)
print("\nSPECIALIST FINAL TEST COMPLETED")
