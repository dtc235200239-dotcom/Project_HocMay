
import numpy as np

file_path = "data/pie_sequences.npz"
print("===== CHECK PIE DATA =====")

try:
    data = np.load(file_path, allow_pickle=True)

    print("Available keys:", data.files)

    for key in data.files:
        arr = data[key]

        print("\nKey:", key)
        print("Shape:", arr.shape)
        print("Data type:", arr.dtype)

        if arr.size > 0:
            print("Sample:", arr.flat[0])

except FileNotFoundError:
    print("ERROR: Không tìm thấy pie_sequences.npz")

except Exception as e:
    print("ERROR:", e)
