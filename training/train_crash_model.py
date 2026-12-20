import pandas as pd
import numpy as np
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

print("=" * 60)
print("SMARTCRASH AI - CRASH DETECTION MODEL TRAINING")
print("=" * 60)

# Load dataset
df = pd.read_csv("data/processed/crash_features.csv")

# Separate input features and target
X = df.drop(columns=["label", "event_id"])
y = df["label"]

# Encode categorical vehicle-size information
X = pd.get_dummies(X, columns=["vehiclesize"], dtype=int)

# Clean feature values
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# Split into training, validation and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))
print("Input features:", X.shape[1])

# Handle class imbalance using training data only
weights = compute_sample_weight(
    class_weight="balanced", y=y_train
)

# Create model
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

print("\nTraining model... Please wait.")

model.fit(
    X_train,
    y_train,
    sample_weight=weights,
    eval_set=[(X_val, y_val)],
    verbose=False
)

print("\nTraining completed!")

# Evaluate on untouched test set
predictions = model.predict(X_test)

print("\nTEST ACCURACY:")
print(accuracy_score(y_test, predictions))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Crash", "Near Miss", "Normal Driving"]
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, predictions))

# Save trained model
model_dir = Path("models/crash_detection")
model_dir.mkdir(parents=True, exist_ok=True)

model.save_model(str(model_dir / "crash_detection_model.json"))

# Save feature order for future predictions
with open(model_dir / "feature_columns.json", "w") as f:
    json.dump(list(X.columns), f, indent=4)

print("\nModel saved successfully!")
print("Location: models/crash_detection/")

print("\nSMARTCRASH AI MODEL TRAINING COMPLETED!")
