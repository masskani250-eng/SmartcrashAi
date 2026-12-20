import json
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score

print("=" * 65)
print("SMARTCRASH AI - SPECIALIST THRESHOLD VALIDATION")
print("=" * 65)

original = pd.read_csv("data/processed/crash_features.csv")
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")
df = pd.read_csv("data/processed/crash_features_v2.csv")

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

# Map original positions to experimental/V3 positions
clean_ids = set(experimental["event_id"])
keep = original["event_id"].isin(clean_ids).to_numpy()
v3_positions = np.where(keep)[0]

position_to_v3 = {
    original_position: v3_position
    for v3_position, original_position in enumerate(v3_positions)
}

val_v3 = np.array([
    position_to_v3[i]
    for i in val_idx
    if i in position_to_v3
])

data = df.reset_index(drop=True)

removed = [
    "label",
    "event_id",
    "vehiclesize",
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability"
]

feature_columns = [
    col for col in data.columns if col not in removed
]

thresholds = {}

for size in ["Heavy", "Light", "Medium"]:

    print("\n" + "-" * 55)
    print("VALIDATING:", size)

    val_rows = val_v3[
        data.iloc[val_v3]["vehiclesize"].to_numpy() == size
    ]

    group = data.iloc[val_rows]

    X_val = group[feature_columns].copy()
    X_val = X_val.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    y_val = group["label"].to_numpy()

    model_dir = Path("models") / (
        "crash_detection_" + size.lower()
    )

    model = XGBClassifier()
    model.load_model(
        str(model_dir / "crash_detection_model.json")
    )

    probabilities = model.predict_proba(X_val)

    best = None

    for threshold in np.arange(0.05, 1.00, 0.01):

        predictions = np.argmax(
            probabilities[:, 1:],
            axis=1
        ) + 1

        predictions[
            probabilities[:, 0] >= threshold
        ] = 0

        crash_precision = precision_score(
            y_val,
            predictions,
            labels=[0],
            average=None,
            zero_division=0
        )[0]

        crash_recall = recall_score(
            y_val,
            predictions,
            labels=[0],
            average=None,
            zero_division=0
        )[0]

        normal_mask = y_val == 2
        false_alarm_rate = (
            np.sum(predictions[normal_mask] == 0)
            / np.sum(normal_mask)
            if np.sum(normal_mask) else 1.0
        )

        if crash_recall >= 0.95:
            candidate = {
                "threshold": round(float(threshold), 2),
                "crash_precision": float(crash_precision),
                "crash_recall": float(crash_recall),
                "normal_false_alarm_rate": float(false_alarm_rate)
            }

            if (
                best is None
                or candidate["crash_precision"] > best["crash_precision"]
                or (
                    candidate["crash_precision"] == best["crash_precision"]
                    and candidate["normal_false_alarm_rate"]
                    < best["normal_false_alarm_rate"]
                )
            ):
                best = candidate

    if best is None:
        print("No threshold achieved 95% crash recall.")
        thresholds[size] = {
            "status": "no_qualifying_threshold"
        }
    else:
        print("Selected threshold:", best["threshold"])
        print("Crash precision:", round(best["crash_precision"], 4))
        print("Crash recall:", round(best["crash_recall"], 4))
        print("Normal false alarm rate:",
              round(best["normal_false_alarm_rate"], 4))

        thresholds[size] = {
            **best,
            "status": "experimental_validation_only"
        }

output = {
    "minimum_validation_crash_recall": 0.95,
    "threshold_search": "0.05 to 0.99 in 0.01 increments",
    "models": thresholds,
    "note": "Thresholds selected on validation records only. Test records remain untouched."
}

output_path = Path("config/specialist_thresholds.json")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump(output, f, indent=4)

print("\nThreshold configuration saved:", output_path)
print("\nVALIDATION COMPLETED")
