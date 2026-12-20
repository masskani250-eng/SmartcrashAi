import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

print("=" * 60)
print("SMARTCRASH AI - EXPERIMENTAL MODEL TRAINING")
print("=" * 60)

# Load original dataset to reproduce the exact baseline split
df = pd.read_csv("data/processed/crash_features.csv")

X = df.drop(columns=["label", "event_id"])
y = df["label"]

X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# Reproduce the original training, validation and test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp
)

# Exclude the two questionable records from training only
clean_mask = X_train["gyro_z_mean"] != 2000.0

X_train_clean = X_train.loc[clean_mask]
y_train_clean = y_train.loc[clean_mask]

print("\nOriginal training records:", len(X_train))
print("Experimental training records:", len(X_train_clean))
print("Excluded from training:", len(X_train) - len(X_train_clean))
print("Common test records:", len(X_test))

# Train experimental model
weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train_clean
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

print("\nTraining experimental model...")

model.fit(
    X_train_clean,
    y_train_clean,
    sample_weight=weights,
    eval_set=[(X_val, y_val)],
    verbose=False
)

# Evaluate on exactly the same test records
predictions = model.predict(X_test)

print("\nEXPERIMENTAL TEST ACCURACY:")
print(accuracy_score(y_test, predictions))

print("\nEXPERIMENTAL CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Crash", "Near Miss", "Normal Driving"]
))

print("\nEXPERIMENTAL CONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# Save experimental model separately
output_dir = Path("models/crash_detection_experimental")
output_dir.mkdir(parents=True, exist_ok=True)

model.save_model(str(output_dir / "crash_detection_model.json"))

import json
with open(output_dir / "feature_columns.json", "w") as f:
    json.dump(list(X.columns), f, indent=4)

print("\nExperimental model saved successfully!")
print("Location:", output_dir)
print("\nEXPERIMENT COMPLETED!")
