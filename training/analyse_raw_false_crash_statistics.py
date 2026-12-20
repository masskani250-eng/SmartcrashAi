from datasets import load_dataset
import numpy as np

dataset = load_dataset(
    "vzc-research-chapter/VZCrash",
    split="train",
    streaming=True
)

target_ids = {1553155, 2074659, 860253, 851346, 1050737}
found = set()
scanned = 0

print("Starting sensor statistics analysis...", flush=True)

for record in dataset:
    scanned += 1
    event_id = record["event_id"]

    if scanned % 5000 == 0:
        print(f"Scanned: {scanned:,}", flush=True)

    if event_id not in target_ids:
        continue

    acc = np.asarray(record["gsensor"], dtype=float)
    gyro = np.asarray(record["gyro"], dtype=float)
    speed = np.asarray(record["gps_speed"], dtype=float)

    print("\n" + "=" * 55, flush=True)
    print("EVENT:", event_id, "LABEL:", record["label"], flush=True)

    for name, values in [("ACCELEROMETER", acc), ("GYROSCOPE", gyro)]:
        print("\n" + name, flush=True)

        for axis, axis_name in enumerate(["X", "Y", "Z"]):
            column = values[:, axis]
            print(
                axis_name,
                "mean:", round(float(np.mean(column)), 4),
                "std:", round(float(np.std(column)), 4),
                "min:", round(float(np.min(column)), 4),
                "max:", round(float(np.max(column)), 4),
                flush=True
            )

    print("\nGPS SPEED", flush=True)
    print("Mean:", round(float(np.mean(speed)), 3), flush=True)
    print("Std:", round(float(np.std(speed)), 3), flush=True)
    print("Min:", round(float(np.min(speed)), 3), flush=True)
    print("Max:", round(float(np.max(speed)), 3), flush=True)

    found.add(event_id)
    print("Records analysed:", len(found), "of 5", flush=True)

    if found == target_ids:
        break

print("\nFinished. Records found:", len(found), "of 5", flush=True)
