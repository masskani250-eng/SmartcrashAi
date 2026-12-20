import json
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier

model_dir = Path("models/crash_detection_v2")

model = XGBClassifier()
model.load_model(str(model_dir / "crash_detection_model.json"))

with open(model_dir / "feature_columns.json", "r") as f:
    feature_columns = json.load(f)

importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

print("=" * 60)
print("SMARTCRASH AI - V2 FEATURE IMPORTANCE")
print("=" * 60)

print(importance.head(20).to_string(index=False))

importance.to_csv(
    "reports/v2_feature_importance.csv",
    index=False
)

print("\nSaved to reports/v2_feature_importance.csv")
