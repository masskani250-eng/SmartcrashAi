from datasets import load_dataset

print("Loading VZCrash dataset...")

dataset = load_dataset(
    "vzc-research-chapter/VZCrash",
    split="train",
    streaming=True,
    token=True
)

results = {
    0: {"total": 0, "z_2000": 0},
    1: {"total": 0, "z_2000": 0},
    2: {"total": 0, "z_2000": 0}
}

for record in dataset:

    label = record["label"]
    gyro = record["gyro"]

    results[label]["total"] += 1

    if gyro and all(
        sample[2] == 2000.0 for sample in gyro
    ):
        results[label]["z_2000"] += 1

print("\nGYROSCOPE Z-AXIS SATURATION ANALYSIS")
print("=" * 50)

for label, name in {
    0: "CRASH",
    1: "NEAR MISS",
    2: "NORMAL DRIVING"
}.items():

    total = results[label]["total"]
    count = results[label]["z_2000"]

    percentage = count / total * 100 if total else 0

    print(f"\n{name}")
    print("Total:", total)
    print("Z-axis always 2000:", count)
    print("Percentage:", round(percentage, 3), "%")

print("\nANALYSIS COMPLETED!")
