from ovarian_validator import validate_ovarian_ultrasound

from pathlib import Path
import base64

import cv2
import joblib
import numpy as np
import pennylane as qml

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Aether Research API",
    description="PCOS quantum-classical research prediction API",
    version="1.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://hybrid-ensemble-ml-for-pcos.vercel.app/"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# MODEL ARTIFACTS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "pcos_model_artifacts"

SCALER_PATH = ARTIFACT_DIR / "scaler_quantum.joblib"

REBUILT_MODEL_PATH = (
    ARTIFACT_DIR
    / "ensemble_rebuilt_local"
    / "meta_des_rebuilt.joblib"
)

ORIGINAL_MODEL_PATH = ARTIFACT_DIR / "meta_des.joblib"

MODEL_PATH = (
    REBUILT_MODEL_PATH
    if REBUILT_MODEL_PATH.exists()
    else ORIGINAL_MODEL_PATH
)

if not SCALER_PATH.exists():
    raise RuntimeError(f"Scaler not found: {SCALER_PATH}")

if not MODEL_PATH.exists():
    raise RuntimeError(f"Meta-DES model not found: {MODEL_PATH}")

scaler = joblib.load(SCALER_PATH)
meta_des = joblib.load(MODEL_PATH)

if getattr(scaler, "n_features_in_", None) != 784:
    raise RuntimeError(
        "Expected a scaler trained on 784 quantum features."
    )


# ============================================================
# QUANTUM CIRCUIT CONFIGURATION
# ============================================================

N_QUBITS = 16
PATCH_SIZE = 4

quantum_device = qml.device(
    "default.qubit",
    wires=N_QUBITS,
)

# Retains the random-layer initialization in the current backend.
np.random.seed(42)

RANDOM_LAYER_WEIGHTS = np.random.uniform(
    0,
    2 * np.pi,
    size=(1, N_QUBITS),
)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8),
)


@qml.qnode(quantum_device)
def quantum_feature_circuit(pixel_values):
    for qubit in range(N_QUBITS):
        qml.RY(
            np.pi * pixel_values[qubit],
            wires=qubit,
        )

    qml.RandomLayers(
        weights=RANDOM_LAYER_WEIGHTS,
        wires=range(N_QUBITS),
    )

    return [
        qml.expval(qml.PauliZ(qubit))
        for qubit in range(N_QUBITS)
    ]


# ============================================================
# IMAGE ENCODING HELPERS
# ============================================================

def image_to_data_url(image):
    """
    Convert a NumPy/OpenCV image to a PNG data URL
    that can be rendered directly by React.
    """
    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise ValueError(
            "Could not encode a preprocessing image."
        )

    encoded = base64.b64encode(
        buffer.tobytes()
    ).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


def create_patch_grid(quantum_image):
    """
    Create a visualization of the 28x28 image divided
    into 49 non-overlapping 4x4 patches.
    """
    image_8bit = np.clip(
        quantum_image * 255,
        0,
        255,
    ).astype(np.uint8)

    enlarged = cv2.resize(
        image_8bit,
        (280, 280),
        interpolation=cv2.INTER_NEAREST,
    )

    grid = cv2.cvtColor(
+        enlarged,
        cv2.COLOR_GRAY2RGB,
    )

    # Draw patch boundaries every 40 pixels.
    for position in range(0, 281, 40):
        coordinate = min(position, 279)

        cv2.line(
            grid,
            (coordinate, 0),
            (coordinate, 279),
            (255, 100, 100),
            1,
        )

        cv2.line(
            grid,
            (0, coordinate),
            (279, coordinate),
            (255, 100, 100),
            1,
        )

    return grid


# ============================================================
# PREPROCESSING + QUANTUM FEATURE EXTRACTION
# ============================================================

def extract_quantum_features(image_bytes):
    """
    Process an uploaded image, extract 784 quantum-derived
    features, and return eight visualization stages.

    NOTE:
    This preserves the operations in the current backend.
    Confirm the order and parameters against the Colab
    training notebook before claiming exact parity.
    """

    # Decode the uploaded image.
    encoded = np.frombuffer(
        image_bytes,
        dtype=np.uint8,
    )

    original_bgr = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR,
    )

    if original_bgr is None:
        raise ValueError(
            "The uploaded file is not a readable image."
        )

    original_rgb = cv2.cvtColor(
        original_bgr,
        cv2.COLOR_BGR2RGB,
    )

    # --------------------------------------------------------
    # STEP 1: Grayscale conversion and resize to 224 x 224
    # --------------------------------------------------------

    gray_original = cv2.cvtColor(
        original_bgr,
        cv2.COLOR_BGR2GRAY,
    )

    gray = cv2.resize(
        gray_original,
        (224, 224),
        interpolation=cv2.INTER_AREA,
    )

    # --------------------------------------------------------
    # STEP 2: CLAHE contrast enhancement
    # --------------------------------------------------------

    clahe_img = clahe.apply(gray)

    # --------------------------------------------------------
    # STEP 3: Adaptive threshold
    # --------------------------------------------------------

    threshold_img = cv2.adaptiveThreshold(
        clahe_img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )

    # --------------------------------------------------------
    # STEP 4: Horizontal flip
    # --------------------------------------------------------

    flipped = cv2.flip(
        clahe_img,
        1,
    )

    # --------------------------------------------------------
    # STEP 5: Rotate by 10 degrees
    # --------------------------------------------------------

    height, width = flipped.shape

    rotation_matrix = cv2.getRotationMatrix2D(
        (width // 2, height // 2),
        10,
        1.0,
    )

    rotated = cv2.warpAffine(
        flipped,
        rotation_matrix,
        (width, height),
        borderMode=cv2.BORDER_REFLECT,
    )

    # --------------------------------------------------------
    # STEP 6: Resize to 28 x 28 and normalize
    # --------------------------------------------------------

    quantum_image = cv2.resize(
        rotated,
        (28, 28),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32) / 255.0

    # --------------------------------------------------------
    # STEP 7: Divide into 49 non-overlapping patches
    # --------------------------------------------------------

    patches = []

    for row in range(0, 28, PATCH_SIZE):
        for col in range(0, 28, PATCH_SIZE):
            patch = quantum_image[
                row:row + PATCH_SIZE,
                col:col + PATCH_SIZE,
            ]

            if patch.shape != (4, 4):
                raise ValueError(
                    "Unexpected quantum patch dimensions."
                )

            patches.append(patch)

    if len(patches) != 49:
        raise ValueError(
            f"Expected 49 patches, got {len(patches)}."
        )

    # --------------------------------------------------------
    # STEP 8: Quantum feature extraction
    # 49 patches x 16 features = 784 features
    # --------------------------------------------------------

    features = []

    for patch in patches:
        pixel_values = patch.reshape(16).astype(
            np.float64
        )

        patch_features = np.asarray(
            quantum_feature_circuit(pixel_values),
            dtype=np.float32,
        ).reshape(-1)

        if patch_features.size != 16:
            raise ValueError(
                "Quantum circuit did not return 16 features."
            )

        features.extend(
            patch_features.tolist()
        )

    result = np.asarray(
        features,
        dtype=np.float32,
    ).reshape(1, 784)

    if not np.isfinite(result).all():
        raise ValueError(
            "Feature extraction returned invalid values."
        )

    # ========================================================
    # PREPARE DISPLAY-ONLY PREPROCESSING VISUALIZATIONS
    # ========================================================

    # These additional images are for visualization only.
    # They do not change the actual quantum feature pipeline.

    flipped_threshold = cv2.flip(threshold_img, 1)

    rotated_threshold = cv2.warpAffine(
        flipped_threshold,
        rotation_matrix,
        (width, height),
        borderMode=cv2.BORDER_REFLECT,
    )

    patch_grid = create_patch_grid(quantum_image)

    stages = [
        {
            "step": 1,
            "name": "Original image",
            "description": "Uploaded ultrasound image",
            "image": image_to_data_url(original_rgb),
        },
        {
            "step": 2,
            "name": "Horizontal flip",
            "description": "Horizontal flip of the CLAHE-enhanced image",
            "image": image_to_data_url(flipped),
        },
        {
            "step": 3,
            "name": "Flipped threshold",
            "description": "Adaptive threshold image after horizontal flipping",
            "image": image_to_data_url(flipped_threshold),
        },
        {
            "step": 4,
            "name": "Grayscale 224 x 224",
            "description": "Grayscale conversion and resizing",
            "image": image_to_data_url(gray),
        },
        {
            "step": 5,
            "name": "CLAHE enhanced",
            "description": "Contrast-limited adaptive histogram equalization",
            "image": image_to_data_url(clahe_img),
        },
        {
            "step": 6,
            "name": "Adaptive threshold",
            "description": "Binary threshold visualization",
            "image": image_to_data_url(threshold_img),
        },
        {
            "step": 7,
            "name": "Rotated image",
            "description": "Flipped CLAHE image rotated by 10 degrees",
            "image": image_to_data_url(rotated),
        },
        {
            "step": 8,
            "name": "Rotated threshold",
            "description": "Flipped threshold image rotated by 10 degrees",
            "image": image_to_data_url(rotated_threshold),
        },
        {
            "step": 9,
            "name": "Final quantum input 28 x 28",
            "description": "Normalized image used for quantum patch extraction",
            "image": image_to_data_url(
                (quantum_image * 255).astype(np.uint8)
            ),
        },
    ]
    return result, stages, image_to_data_url(patch_grid)

# ============================================================
# GENERAL ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "message": "Aether Research API is running",
        "status": "ok",
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True,
        "model_file": MODEL_PATH.name,
        "feature_count": 784,
    }


# ============================================================
# IMAGE PREDICTION ENDPOINT
# ============================================================

@app.post("/api/predict-image")
async def predict_image(
    file: UploadFile = File(...),
):
    allowed_types = {
        "image/png",
        "image/jpeg",
        "image/webp",
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=(
                "Upload a PNG, JPEG, or WebP ultrasound image."
            ),
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be 10 MB or smaller.",
        )

    try:
        try:
            validation = validate_ovarian_ultrasound(image_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not validation['valid']:
            raise HTTPException(
                status_code=400,
                detail=(
                    'Please upload an ovarian ultrasound image. '
                    f"Image classified as {validation['class_name']}."
                ),
            )

        # Preprocessing, quantum feature extraction,
        # and intermediate image generation.
        features, preprocessing_stages, patch_visualization = (
            extract_quantum_features(image_bytes)
        )

        # Apply the saved training scaler.
        scaled = scaler.transform(features)

        # Predict the class.
        prediction = int(
            np.asarray(
                meta_des.predict(scaled)
            ).ravel()[0]
        )

        if prediction not in (0, 1):
            raise ValueError(
                f"Unexpected predicted label: {prediction}"
            )

        # Dataset label mapping used by this project:
        # 0 = PCOS, 1 = Non-PCOS
        class_names = {
            0: "PCOS",
            1: "Non-PCOS",
        }

        probabilities = {}

        if hasattr(meta_des, "predict_proba"):
            probability_values = np.asarray(
                meta_des.predict_proba(scaled)
            ).reshape(-1)

            classes = np.asarray(
                getattr(meta_des, "classes_", [0, 1])
            ).astype(int)

            probabilities = {
                class_names[int(label)]: float(probability)
                for label, probability in zip(
                    classes,
                    probability_values,
                )
                if int(label) in class_names
            }

        return {
    "prediction": prediction,
    "predicted_class": class_names[prediction],
    "probabilities": probabilities,
    "features_extracted": int(features.shape[1]),

    "preprocessing_stages": preprocessing_stages,

    "quantum_patch_visualization": patch_visualization,

    "quantum_details": {
        "image_size": "28 x 28",
        "patch_count": 49,
        "patch_size": "4 x 4",
        "features_per_patch": 16,
        "total_quantum_features": 784,
    },

    "research_notice": (
        "Research prototype only; "
        "this is not a clinical diagnosis."
    ),
}

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        ) from exc



