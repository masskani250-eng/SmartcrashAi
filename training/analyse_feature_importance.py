from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier

model_path = Path("models/crash_detection/crash_detection_model.json")

model = XGBClassifier()
model.load_model(str(model_path))

importance = pd.DataFrame({
    "Feature": model.get_booster().feature_names,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("=" * 55)
print("SMARTCRASH AI - FEATURE IMPORTANCE ANALYSIS")
print("=" * 55)

print("\nTop 15 important features:\n")
print(importance.head(15).to_string(index=False))

importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)

print("\nFull feature importance saved to reports/feature_importance.csv")
