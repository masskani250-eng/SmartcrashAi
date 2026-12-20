from datasets import load_dataset
import numpy as np
import pandas as pd
from pathlib import Path

print("=" * 50)
print("SMARTCRASH AI - DATASET PREPARATION")
print("=" * 50)


def extract_features(record):

    features = {}

    # Accelerometer features
    acceleration = np.array(record["gsensor"], dtype=np.float32)

    for axis, name in enumerate(["x", "y", "z"]):
        values = acceleration[:, axis]

        features[f"acc_{name}_mean"] = np.mean(values)
        features[f"acc_{name}_std"] = np.std(values)
        features[f"acc_{name}_min"] = np.min(values)
        features[f"acc_{name}_max"] = np.max(values)

    # Gyroscope features
    gyroscope = np.array(record["gyro"], dtype=np.float32)

    for axis, name in enumerate(["x", "y", "z"]):
        values = gyroscope[:, axis]

        features[f"gyro_{name}_mean"] = np.mean(values)
        features[f"gyro_{name}_std"] = np.std(values)
        features[f"gyro_{name}_min"] = np.min(values)
        features[f"gyro_{name}_max"] = np.max(values)

    # GPS speed features
    speed = np.array(record["gps_speed"], dtype=np.float32)

    features["speed_mean"] = np.mean(speed)
    features["speed_std"] = np.std(speed)
    features["speed_min"] = np.min(speed)
    features["speed_max"] = np.max(speed)

    # Additional event information
    features["vehiclesize"] = record["vehiclesize"]
    features["gyro_is_hd"] = int(record["gyro_is_hd"])

    features["label"] = record["label"]
    features["event_id"] = record["event_id"]

    return features


def main():

    print("\nConnecting to VZCrash dataset...")

    dataset = load_dataset(
        "vzc-research-chapter/VZCrash",
        split="train",
        streaming=True,
        token=True
    )

    print("Dataset connected!")

    rows = []

    print("\nExtracting sensor features...")

    for index, record in enumerate(dataset):

        try:
            rows.append(extract_features(record))

        except (ValueError, TypeError, IndexError) as error:
            print(f"Skipping invalid record {record.get('event_id')}: {error}")

        if (index + 1) % 1000 == 0:
            print(f"Processed {index + 1} records")

    if not rows:
        raise RuntimeError("No valid records were extracted.")

    dataframe = pd.DataFrame(rows)

    output_folder = Path("data/processed")
    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / "crash_features.csv"

    dataframe.to_csv(output_file, index=False)

    print("\n" + "=" * 50)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 50)

    print("Total valid records:", len(dataframe))
    print("Total features:", len(dataframe.columns) - 2)
    print("\nClass distribution:")
    print(dataframe["label"].value_counts().sort_index())

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()