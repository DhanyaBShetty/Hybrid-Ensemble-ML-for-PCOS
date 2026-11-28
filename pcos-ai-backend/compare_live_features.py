from pathlib import Path
import numpy as np

folder = Path("verification")

live = np.load(folder / "local_live_features.npy")
saved = np.load(folder / "X_test.npy")

print("Live shape:", live.shape)
print("Saved test shape:", saved.shape)

if live.shape[1] != saved.shape[1]:
    print("ERROR: Feature dimensions do not match.")
else:
    differences = np.max(np.abs(saved - live), axis=1)
    closest = int(np.argmin(differences))

    print("Closest saved test row:", closest)
    print("Minimum maximum-absolute difference:",
          float(differences[closest]))

    if np.allclose(live[0], saved[closest], rtol=1e-5, atol=1e-6):
        print("RESULT: Exact numerical match within tolerance.")
    else:
        print("RESULT: No exact numerical match within tolerance.")