import json
import numpy as np
import pandas as pd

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
print("SMARTCRASH AI - V3 VEHICLE SIZE PERFORMANCE")
print("=" * 65)

THRESHOLD = 0.61

# Load dataset
df = pd.read_csv("data/processed/crash_features_v2.csv")
original = pd.read_csv("data/processed/crash_features.csv")
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")

# Recreate original train/validation/test split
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

# Map experimental records to original positions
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

test_data = df.iloc[test_v3].reset_index(drop=True)

# Prepare V3 features
removed_features = [
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability"
]

X = test_data.drop(
    columns=["label", "event_id", "vehiclesize"] + removed_features
)

X["vehiclesize"] = test_data["vehiclesize"]
X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# Load V3 model
model_dir = "models/crash_detection_v3"

model = XGBClassifier()
model.load_model(
    model_dir + "/crash_detection_model.json"
)

with open(model_dir + "/feature_columns.json", "r") as f:
    feature_columns = json.load(f)

X = X.reindex(columns=feature_columns, fill_value=0)

# Apply the same threshold logic
probabilities = model.predict_proba(X)

predictions = np.argmax(
    probabilities[:, 1:],
    axis=1
) + 1

predictions[probabilities[:, 0] >= THRESHOLD] = 0

test_data["prediction"] = predictions

# Evaluate each vehicle-size group
for vehicle_size in sorted(test_data["vehiclesize"].unique()):

    group = test_data[
        test_data["vehiclesize"] == vehicle_size
    ]

    actual = group["label"].to_numpy()
    predicted = group["prediction"].to_numpy()

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1, 2]
    )

    crash_mask = actual == 0
    normal_mask = actual == 2

    crash_precision = precision_score(
        actual,
        predicted,
        labels=[0],
        average=None,
        zero_division=0
    )[0]

    crash_recall = recall_score(
        actual,
        predicted,
        labels=[0],
        average=None,
        zero_division=0
    )[0]

    crash_f1 = f1_score(
        actual,
        predicted,
        labels=[0],
        average=None,
        zero_division=0
    )[0]

    false_crashes = int(np.sum(predicted[normal_mask] == 0))
    normal_count = int(np.sum(normal_mask))

    false_alarm_rate = (
        false_crashes / normal_count
        if normal_count else float("nan")
    )

    print("\n" + "-" * 55)
    print("VEHICLE SIZE:", vehicle_size)
    print("Records:", len(group))
    print("Accuracy:", round(accuracy_score(actual, predicted), 4))
    print("Crash precision:", round(crash_precision, 4))
    print("Crash recall:", round(crash_recall, 4))
    print("Crash F1:", round(crash_f1, 4))
    print("Normal-driving records:", normal_count)
    print("False crash predictions:", false_crashes)
    print("Normal false alarm rate:", round(false_alarm_rate, 4))

    print("\nConfusion matrix:")
    print(matrix)

print("\nVEHICLE SIZE ANALYSIS COMPLETED")
