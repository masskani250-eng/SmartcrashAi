from datasets import load_dataset
from collections import Counter

print("SMARTCRASH AI - CLASS DISTRIBUTION")

try:
    ds = load_dataset(
        "vzc-research-chapter/VZCrash",
        split="train",
        streaming=True,
        token=True
    )

    counts = Counter()

    print("\nCounting dataset labels...")

    for record in ds:
        counts[record["label"]] += 1

    label_names = {
        0: "Crash",
        1: "Near miss",
        2: "Normal driving"
    }

    print("\nCLASS DISTRIBUTION")
    print("-" * 35)

    for label in sorted(label_names):
        print(
            f"{label_names[label]}: "
            f"{counts[label]} records"
        )

    print("\nTotal records:", sum(counts.values()))

except Exception as e:
    print("\nERROR:")
    print(e)