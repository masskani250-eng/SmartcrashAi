from datasets import load_dataset

print("Loading original VZCrash records...")

dataset = load_dataset(
    "vzc-research-chapter/VZCrash",
    split="train",
    streaming=True,
    token=True
)

target_ids = {10697, 11269}
found = set()

for record in dataset:
    if record["event_id"] in target_ids:
        print("\nEvent ID:", record["event_id"])
        print("Label:", record["label"])
        print("Gyroscope samples:")
        print(record["gyro"][:10])
        found.add(record["event_id"])

    if found == target_ids:
        break

print("\nInspection completed.")
print("Events found:", found)
