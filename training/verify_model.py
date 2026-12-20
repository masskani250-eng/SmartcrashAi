from pathlib import Path
import json
from xgboost import XGBClassifier

model_path = Path("models/crash_detection/crash_detection_model.json")
features_path = Path("models/crash_detection/feature_columns.json")

print("Checking saved model...")

model = XGBClassifier()
model.load_model(str(model_path))

with open(features_path, "r") as f:
    features = json.load(f)

print("\nMODEL LOADED SUCCESSFULLY!")
print("Number of input features:", len(features))
print("Model classes:", model.classes_)
print("\nSMARTCRASH AI MODEL VERIFICATION PASSED!")
