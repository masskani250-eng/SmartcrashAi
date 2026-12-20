from pathlib import Path

path = Path("training/analyse_crash_threshold.py")
code = path.read_text(encoding="utf-8")

old = """    predictions = np.argmax(probabilities, axis=1)

    # Override prediction when crash probability reaches threshold
    crash_mask = probabilities[:, 0] >= threshold
    predictions[crash_mask] = 0
"""

new = """    # Choose between near miss and normal driving first
    predictions = np.argmax(probabilities[:, 1:], axis=1) + 1

    # Declare crash only when threshold is reached
    crash_mask = probabilities[:, 0] >= threshold
    predictions[crash_mask] = 0
"""

if old not in code:
    raise RuntimeError("Old prediction logic not found. No changes made.")

path.write_text(code.replace(old, new), encoding="utf-8")

print("Prediction logic corrected successfully!")
