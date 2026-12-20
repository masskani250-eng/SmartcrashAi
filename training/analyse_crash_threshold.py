import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, accuracy_score
from xgboost import XGBClassifier

print("=" * 60)
print("SMARTCRASH AI - CRASH THRESHOLD ANALYSIS")
print("=" * 60)

# Recreate the original split
original = pd.read_csv("data/processed/crash_features.csv")
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")
v2 = pd.read_csv("data/processed/crash_features_v2.csv")

_, temp_idx = train_test_split(
    np.arange(len(original)),
    test_size=0.30,
    random_state=42,
    stratify=original["label"]
)

val_idx, _ = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=original["label"].iloc[temp_idx]
)

# Match V2 records to original row positions
clean_ids = set(experimental["event_id"])
keep_positions = np.where(
    original["event_id"].isin(clean_ids).to_numpy()
)[0]

position_to_v2 = {
    original_position: v2_position
    for v2_position, original_position in enumerate(keep_positions)
}

val_v2 = [
    position_to_v2[i]
    for i in val_idx
    if i in position_to_v2
]

X = v2.drop(columns=["label", "event_id"])
y = v2["label"]

X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

X_val = X.iloc[val_v2]
y_val = y.iloc[val_v2]

# Load the saved V2 model
model = XGBClassifier()
model.load_model(
    "models/crash_detection_v2/crash_detection_model.json"
)

probabilities = model.predict_proba(X_val)

print("\nValidation records:", len(X_val))
print("Searching crash thresholds...")

results = []

for threshold in np.arange(0.05, 0.96, 0.01):

    # Choose between near miss and normal driving first
    predictions = np.argmax(probabilities[:, 1:], axis=1) + 1

    # Declare crash only when threshold is reached
    crash_mask = probabilities[:, 0] >= threshold
    predictions[crash_mask] = 0

    crash_precision = precision_score(
        y_val, predictions, labels=[0], average=None,
        zero_division=0
    )[0]

    crash_recall = recall_score(
        y_val, predictions, labels=[0], average=None,
        zero_division=0
    )[0]

    non_crash = y_val.to_numpy() != 0
    false_crashes = np.sum(
        (predictions == 0) & non_crash
    )

    false_alarm_rate = (
        false_crashes / np.sum(non_crash)
    )

    accuracy = accuracy_score(y_val, predictions)

    results.append({
        "threshold": round(float(threshold), 2),
        "crash_precision": crash_precision,
        "crash_recall": crash_recall,
        "false_alarm_rate": false_alarm_rate,
        "accuracy": accuracy
    })

results_df = pd.DataFrame(results)

eligible = results_df[
    results_df["crash_recall"] >= 0.95
]

print("\nTHRESHOLDS WITH AT LEAST 95% CRASH RECALL:")

if eligible.empty:
    print("No tested threshold met the target.")
else:
    best = eligible.sort_values(
        ["crash_precision", "false_alarm_rate"],
        ascending=[False, True]
    ).iloc[0]

    print(eligible.to_string(index=False))

    print("\nSELECTED EXPERIMENTAL THRESHOLD")
    print("Threshold:", best["threshold"])
    print("Crash precision:", round(best["crash_precision"], 4))
    print("Crash recall:", round(best["crash_recall"], 4))
    print("False alarm rate:", round(best["false_alarm_rate"], 4))
    print("Accuracy:", round(best["accuracy"], 4))

    Path("reports").mkdir(exist_ok=True)
    results_df.to_csv(
        "reports/crash_threshold_analysis.csv",
        index=False
    )

    print("\nFull threshold results saved to:")
    print("reports/crash_threshold_analysis.csv")

print("\nTHRESHOLD ANALYSIS COMPLETED!")
