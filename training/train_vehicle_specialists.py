import json
import numpy as np
import pandas as pd

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("=" * 65)
print("SMARTCRASH AI - VEHICLE SPECIALIST MODEL TRAINING")
print("=" * 65)

df = pd.read_csv("data/processed/crash_features_v2.csv")
original = pd.read_csv("data/processed/crash_features.csv")
experimental = pd.read_csv("data/processed/crash_features_experimental.csv")

# Recreate the original split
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

# Map experimental rows to original positions
clean_ids = set(experimental["event_id"])
keep = original["event_id"].isin(clean_ids).to_numpy()
v3_positions = np.where(keep)[0]

position_to_v3 = {
    original_position: v3_position
    for v3_position, original_position in enumerate(v3_positions)
}

train_v3 = np.array([
    position_to_v3[i] for i in train_idx if i in position_to_v3
])

test_v3 = np.array([
    position_to_v3[i] for i in test_idx if i in position_to_v3
])

data = df.reset_index(drop=True)

# Keep original sensor and GPS features, excluding vehicle-size indicators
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

print("\nSpecialist input features:", len(feature_columns))
print("Vehicle-size one-hot columns excluded.")

for size in ["Heavy", "Light", "Medium"]:

    print("\n" + "-" * 60)
    print("TRAINING SPECIALIST:", size)

    train_mask = data.iloc[train_v3]["vehiclesize"].to_numpy() == size
    test_mask = data.iloc[test_v3]["vehiclesize"].to_numpy() == size

    train_rows = train_v3[train_mask]
    test_rows = test_v3[test_mask]

    train_data = data.iloc[train_rows]
    test_data = data.iloc[test_rows]

    X_train = train_data[feature_columns].copy()
    y_train = train_data["label"]

    X_test = test_data[feature_columns].copy()
    y_test = test_data["label"]

    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training class counts:")
    print(y_train.value_counts().sort_index().to_dict())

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

    model.fit(
        X_train,
        y_train,
        sample_weight=weights,
        verbose=False
    )

    probabilities = model.predict_proba(X_test)

    predictions = np.argmax(
        probabilities[:, 1:],
        axis=1
    ) + 1

    predictions[probabilities[:, 0] >= 0.61] = 0

    print("\nSpecialist test accuracy:")
    print(accuracy_score(y_test, predictions))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=["Crash", "Near Miss", "Normal Driving"],
        zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1, 2]))

    output_dir = Path("models") / ("crash_detection_" + size.lower())
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_model(str(output_dir / "crash_detection_model.json"))

    with open(output_dir / "feature_columns.json", "w") as f:
        json.dump(feature_columns, f, indent=4)

    print("Saved specialist model:", output_dir)

print("\nALL SPECIALIST MODELS TRAINED")
