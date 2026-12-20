import pandas as pd
import numpy as np
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

print("=" * 60)
print("SMARTCRASH AI - MODEL V3 TRAINING")
print("=" * 60)

# Load V2 dataset
df = pd.read_csv("data/processed/crash_features_v2.csv")

# Remove only the four engineered features
removed_features = [
    "acc_magnitude_mean",
    "gyro_magnitude_mean",
    "acc_variability",
    "gyro_variability"
]

X = df.drop(columns=["label", "event_id"] + removed_features)
y = df["label"]

X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# Reproduce the original data split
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

# Map original split positions to experimental dataset rows
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")

clean_ids = set(experimental["event_id"])
keep = original["event_id"].isin(clean_ids).to_numpy()

v3_positions = np.where(keep)[0]

position_to_v3 = {
    original_position: v3_position
    for v3_position, original_position in enumerate(v3_positions)
}

train_v3 = np.array([position_to_v3[i] for i in train_idx if i in position_to_v3])
val_v3 = np.array([position_to_v3[i] for i in val_idx if i in position_to_v3])
test_v3 = np.array([position_to_v3[i] for i in test_idx if i in position_to_v3])

X_train, y_train = X.iloc[train_v3], y.iloc[train_v3]
X_val, y_val = X.iloc[val_v3], y.iloc[val_v3]
X_test, y_test = X.iloc[test_v3], y.iloc[test_v3]

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))
print("Input features:", X.shape[1])
print("Removed features:", removed_features)

weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

print("\nTraining V3 model...")

model.fit(
    X_train,
    y_train,
    sample_weight=weights,
    eval_set=[(X_val, y_val)],
    verbose=False
)

predictions = model.predict(X_test)

print("\nV3 TEST ACCURACY:")
print(accuracy_score(y_test, predictions))

print("\nV3 CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Crash", "Near Miss", "Normal Driving"]
))

print("\nV3 CONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

output_dir = Path("models/crash_detection_v3")
output_dir.mkdir(parents=True, exist_ok=True)

model.save_model(str(output_dir / "crash_detection_model.json"))

with open(output_dir / "feature_columns.json", "w") as f:
    json.dump(list(X.columns), f, indent=4)

print("\nV3 MODEL SAVED SUCCESSFULLY!")
print("Location:", output_dir)

print("\nMODEL V3 TRAINING COMPLETED!")
