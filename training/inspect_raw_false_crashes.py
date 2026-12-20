from datasets import load_dataset

dataset = load_dataset(
    "vzc-research-chapter/VZCrash",
    split="train",
    streaming=True
)

target_ids = {
    1553155,
    2074659,
    860253,
    851346,
    1050737
}

found = set()
scanned = 0

print("Starting raw sensor investigation...", flush=True)

for record in dataset:

    scanned += 1
    event_id = record["event_id"]

    if scanned % 5000 == 0:
        print(f"Records scanned: {scanned:,}", flush=True)

    if event_id in target_ids:

        print("\nEvent ID:", event_id, flush=True)
        print("Label:", record["label"])
        print("Vehicle size:", record["vehiclesize"])
        print("Accelerometer:", record["gsensor"][:5])
        print("Gyroscope:", record["gyro"][:5])
        print("GPS speed:", record["gps_speed"][:10])

        found.add(event_id)

    if found == target_ids:
        break

print("\nRecords scanned:", scanned)
print("Records found:", len(found), "of", len(target_ids))
