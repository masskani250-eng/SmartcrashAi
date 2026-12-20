import pandas as pd
import numpy as np
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

print("=" * 60)
print("SMARTCRASH AI - MODEL V2 TRAINING")
print("=" * 60)

# Load V2 dataset
df = pd.read_csv("data/processed/crash_features_v2.csv")

X = df.drop(columns=["label", "event_id"])
y = df["label"]

X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# Reproduce the same original data split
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

# Map original split positions to V2 dataset rows
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")

clean_ids = set(experimental["event_id"])
keep = original["event_id"].isin(clean_ids).to_numpy()

v2_positions = np.where(keep)[0]

position_to_v2 = {
    original_position: v2_position
    for v2_position, original_position in enumerate(v2_positions)
}

train_v2 = np.array([position_to_v2[i] for i in train_idx if i in position_to_v2])
val_v2 = np.array([position_to_v2[i] for i in val_idx if i in position_to_v2])
test_v2 = np.array([position_to_v2[i] for i in test_idx if i in position_to_v2])

X_train, y_train = X.iloc[train_v2], y.iloc[train_v2]
X_val, y_val = X.iloc[val_v2], y.iloc[val_v2]
X_test, y_test = X.iloc[test_v2], y.iloc[test_v2]

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))
print("Input features:", X.shape[1])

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

print("\nTraining V2 model...")

model.fit(
    X_train,
    y_train,
    sample_weight=weights,
    eval_set=[(X_val, y_val)],
    verbose=False
)

predictions = model.predict(X_test)

print("\nV2 TEST ACCURACY:")
print(accuracy_score(y_test, predictions))

print("\nV2 CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Crash", "Near Miss", "Normal Driving"]
))

print("\nV2 CONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

output_dir = Path("models/crash_detection_v2")
output_dir.mkdir(parents=True, exist_ok=True)

model.save_model(str(output_dir / "crash_detection_model.json"))

with open(output_dir / "feature_columns.json", "w") as f:
    json.dump(list(X.columns), f, indent=4)

print("\nV2 MODEL SAVED SUCCESSFULLY!")
print("Location:", output_dir)

print("\nMODEL V2 TRAINING COMPLETED!")
