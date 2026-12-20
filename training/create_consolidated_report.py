import json
from pathlib import Path
from datetime import date

report = {
    "project": "SmartCrash AI",
    "report_title": "Consolidated Crash Detection Model Evaluation",
    "report_date": str(date.today()),

    "dataset": {
        "name": "VZCrash",
        "classes": [
            "crash",
            "near_miss",
            "normal_driving"
        ],
        "original_records": 137954,
        "experimental_records": 137952,
        "test_records": 20694
    },

    "default_prediction_comparison": {
        "evaluation": "Held-out test set",
        "models": {
            "original": {
                "accuracy": 0.7883444477
            },
            "experimental": {
                "accuracy": 0.7894075577
            },
            "v2": {
                "accuracy": 0.7889726491
            },
            "v3": {
                "accuracy": 0.7894075577
            }
        },
        "conclusion": (
            "V3 has the highest reported default-prediction accuracy, "
            "tied with the experimental model. Differences are very small."
        )
    },

    "threshold_comparison": {
        "evaluation": "Same held-out test records",
        "threshold": 0.61,
        "threshold_selection": "Validation data",
        "models": {
            "v2": {
                "accuracy": 0.790953899681067,
                "crash_precision": 0.90,
                "crash_recall": 0.95,
                "crash_f1": 0.92,
                "normal_false_alarm_rate": 0.0184
            },
            "v3": {
                "accuracy": 0.7912921619793177,
                "crash_precision": 0.90,
                "crash_recall": 0.95,
                "crash_f1": 0.92,
                "normal_false_alarm_rate": 0.01826
            }
        },
        "conclusion": (
            "V3 marginally outperformed V2 at the same threshold. "
            "The improvement is too small to establish a meaningful advantage."
        )
    },

    "vehicle_specialist_test": {
        "evaluation": "Vehicle-specific held-out test subsets",
        "thresholds_selected_using": "Validation data",
        "models": {
            "heavy": {
                "threshold": 0.35,
                "test_records": 3332,
                "accuracy": 0.8571428571428571,
                "crash_precision": 0.879950495049505,
                "crash_recall": 0.948,
                "crash_f1": 0.9127086007702182,
                "normal_false_alarm_rate": 0.031209362808842653
            },
            "light": {
                "threshold": 0.68,
                "test_records": 3063,
                "accuracy": 0.8135814560888018,
                "crash_precision": 0.9241935483870968,
                "crash_recall": 0.9168,
                "crash_f1": 0.9204819277108434,
                "normal_false_alarm_rate": 0.017616580310880828
            },
            "medium": {
                "threshold": 0.66,
                "test_records": 7225,
                "accuracy": 0.8088581314878893,
                "crash_precision": 0.9305717619603268,
                "crash_recall": 0.951103160405486,
                "crash_f1": 0.9407254497198466,
                "normal_false_alarm_rate": 0.02044653349001175
            }
        }
    },

    "model_selection": {
        "recommended_general_model": "V3",
        "status": "Experimental prototype",
        "reason": (
            "V3 has the strongest reported overall threshold-based "
            "test result among the general models, although its advantage "
            "over V2 is marginal."
        ),
        "specialist_models": (
            "Retain as experimental alternatives. They do not consistently "
            "improve crash recall over general V3."
        )
    },

    "limitations": [
        "Results are from the VZCrash dataset and may not generalize to other vehicles or roads.",
        "The two excluded gyroscope records require further investigation.",
        "Class probabilities have not been established as calibrated probabilities.",
        "Crash detection does not establish actual occupant injury.",
        "Vehicle-specific performance depends on the available dataset distribution.",
        "No real-world vehicle hardware or emergency-service integration has been validated.",
        "These models are not safety-certified and must not independently trigger real emergency dispatch."
    ]
}

path = Path("reports/consolidated_model_evaluation.json")
path.parent.mkdir(parents=True, exist_ok=True)

with open(path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("CONSOLIDATED MODEL REPORT SAVED!")
print("Location:", path)
print("General model recommendation:", report["model_selection"]["recommended_general_model"])
print("Status:", report["model_selection"]["status"])
