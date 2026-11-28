
from pathlib import Path
import numpy as np
from main import extract_quantum_features

image_path = Path("verification/sample_ultrasound.jpg")
output_path = Path("verification/local_live_features.npy")

image_bytes = image_path.read_bytes()
features, stages = extract_quantum_features(image_bytes)

assert features.shape == (1, 784), features.shape
assert np.isfinite(features).all()

np.save(output_path, features)

print("Image:", image_path)
print("Feature shape:", features.shape)
print("Feature range:", float(features.min()), float(features.max()))
print("Feature sample:", features[0, :10])
print("Saved:", output_path)
