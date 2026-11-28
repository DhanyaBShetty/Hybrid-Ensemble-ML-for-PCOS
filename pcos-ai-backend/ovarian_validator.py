from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model


# ============================================================
# LOAD SHARED OVARIAN ULTRASOUND VALIDATOR
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

VALIDATOR_PATH = (
    ROOT
    / "pcos_model_artifacts"
    / "ovarian_validator_improved.keras"
)

if not VALIDATOR_PATH.exists():
    raise RuntimeError(
        f"Validator model not found: {VALIDATOR_PATH}"
    )

validator_model = load_model(
    VALIDATOR_PATH,
    compile=False
)


# Class mapping
CLASS_NAMES = {
    0: "non_ultrasound",
    1: "other_ultrasound",
    2: "ovarian_ultrasound",
}


# ============================================================
# VALIDATE UPLOADED IMAGE
# ============================================================

def validate_ovarian_ultrasound(image_bytes):

    encoded = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    # Convert BGR to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Resize to model input dimensions
    image = cv2.resize(
        image,
        (224, 224)
    )

    # Keep original 0-255 range.
    # Preprocessing is already included in the model.
    image = image.astype(np.float32)

    image = np.expand_dims(
        image,
        axis=0
    )

    probabilities = validator_model.predict(
        image,
        verbose=0
    )[0]

    predicted_class = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_class]
    )

    return {
        "valid": predicted_class == 2,
        "class_name": CLASS_NAMES[predicted_class],
        "confidence": confidence,
    }

