
import numpy as np

data = np.load("data/pie_sequences.npz")

y = data["y"]
sets = data["set"]

print("===== LABEL DISTRIBUTION =====")

values, counts = np.unique(y, return_counts=True)

for value, count in zip(values, counts):
    print(f"Label {value}: {count} samples")

print("\n===== DATASET SPLIT =====")

for name in np.unique(sets):
    count = np.sum(sets == name)
    print(f"{name}: {count} samples")

print("\n===== CHECK DATA =====")

print("Total samples:", len(y))
print("Missing labels:", np.isnan(y).sum())
print("Unique labels:", np.unique(y))
