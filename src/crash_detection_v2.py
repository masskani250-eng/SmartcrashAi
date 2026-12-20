import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier


class CrashDetectionV2:

    def __init__(self):
        base_dir = Path(__file__).resolve().parent.parent

        model_dir = base_dir / "models" / "crash_detection_v2"
        config_file = base_dir / "config" / "crash_threshold.json"

        self.model = XGBClassifier()
        self.model.load_model(
            str(model_dir / "crash_detection_model.json")
        )

        with open(model_dir / "feature_columns.json", "r") as file:
            self.feature_columns = json.load(file)

        with open(config_file, "r", encoding="utf-8-sig") as file:
            config = json.load(file)

        self.crash_threshold = config["crash_threshold"]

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

        # First choose between near miss and normal driving
        predicted_class = int(
            np.argmax(probabilities[1:]) + 1
        )

        # Apply the experimental crash threshold
        if probabilities[0] >= self.crash_threshold:
            predicted_class = 0

        return {
            "prediction": self.labels[predicted_class],
            "class_id": predicted_class,
            "crash_threshold": self.crash_threshold,
            "probabilities": {
                self.labels[i]: round(float(probabilities[i]), 4)
                for i in range(3)
            },
            "model_version": "V2",
            "status": "experimental_validation_only"
        }
