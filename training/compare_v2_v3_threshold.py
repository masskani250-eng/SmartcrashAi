import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

print("=" * 65)
print("SMARTCRASH AI - V2 VS V3 THRESHOLD COMPARISON")
print("=" * 65)

THRESHOLD = 0.61

# Recreate the original split
original = pd.read_csv("data/processed/crash_features.csv")
original_y = original["label"]

train_idx, temp_idx = train_test_split(
    np.arange(len(original)),
    test_size=0.30,
    random_state=42,
    stratify=original_y
)

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=original_y.iloc[temp_idx]
)

# Match experimental records to original positions
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")
clean_ids = set(experimental["event_id"])
keep = original["event_id"].isin(clean_ids).to_numpy()

v2_positions = np.where(keep)[0]
position_to_v2 = {
    original_position: v2_position
    for v2_position, original_position in enumerate(v2_positions)
}

test_v2 = np.array([
    position_to_v2[i] for i in test_idx if i in position_to_v2
])

y = pd.read_csv("data/processed/crash_features_v2.csv")["label"]
y_test = y.iloc[test_v2]

# Load both datasets
df_v2 = pd.read_csv("data/processed/crash_features_v2.csv")

removed_features = [
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability"
]

df_v3 = df_v2.drop(columns=removed_features)

def prepare_features(df):
    X = df.drop(columns=["label", "event_id"])
    X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)

X_v2 = prepare_features(df_v2).iloc[test_v2]
X_v3 = prepare_features(df_v3).iloc[test_v2]

def evaluate_model(version, model_path, columns_path, X):
    model = XGBClassifier()
    model.load_model(model_path)

    import json
    with open(columns_path, "r") as f:
        columns = json.load(f)

    X = X.reindex(columns=columns, fill_value=0)

    probabilities = model.predict_proba(X)

    # First choose between near miss and normal driving
    predictions = np.argmax(probabilities[:, 1:], axis=1) + 1

    # Then apply the crash threshold
    predictions[probabilities[:, 0] >= THRESHOLD] = 0

    print("\n" + "-" * 55)
    print(version)
    print("Threshold:", THRESHOLD)
    print("Accuracy:", accuracy_score(y_test, predictions))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Crash", "Near Miss", "Normal Driving"]
    ))

    matrix = confusion_matrix(y_test, predictions)
    print("Confusion matrix:")
    print(matrix)

    normal_mask = (y_test.to_numpy() == 2)
    false_crashes = int(np.sum(predictions[normal_mask] == 0))
    normal_count = int(np.sum(normal_mask))

    print(
        "Normal-driving false crash rate:",
        round(false_crashes / normal_count, 5)
    )

    return matrix

v2_matrix = evaluate_model(
    "V2 THRESHOLD RESULTS",
    "models/crash_detection_v2/crash_detection_model.json",
    "models/crash_detection_v2/feature_columns.json",
    X_v2
)

v3_matrix = evaluate_model(
    "V3 THRESHOLD RESULTS",
    "models/crash_detection_v3/crash_detection_model.json",
    "models/crash_detection_v3/feature_columns.json",
    X_v3
)

print("\nCOMPARISON COMPLETED")
