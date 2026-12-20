import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier


class CrashDetection:

    def __init__(self):
        base_dir = Path(__file__).resolve().parent.parent
        model_dir = base_dir / "models" / "crash_detection"

        self.model = XGBClassifier()
        self.model.load_model(
            str(model_dir / "crash_detection_model.json")
        )

        with open(model_dir / "feature_columns.json", "r") as file:
            self.feature_columns = json.load(file)

        self.labels = {
            0: "CRASH",
            1: "NEAR MISS",
            2: "NORMAL DRIVING"
        }

    def predict(self, sensor_features):

        data = pd.DataFrame([sensor_features])

        data = pd.get_dummies(
            data,
            columns=["vehiclesize"],
            dtype=int
        )

        data = data.reindex(
            columns=self.feature_columns,
            fill_value=0
        )

        data = data.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

        probabilities = self.model.predict_proba(data)[0]

        predicted_class = int(np.argmax(probabilities))

        return {
            "prediction": self.labels[predicted_class],
            "class_id": predicted_class,
            "probabilities": {
                self.labels[i]: round(float(probabilities[i]), 4)
                for i in range(3)
            }
        }
