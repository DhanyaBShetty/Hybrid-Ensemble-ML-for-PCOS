from ovarian_validator import validate_ovarian_ultrasound
from pathlib import Path
import base64

import cv2
import joblib
import numpy as np
from scipy.stats import skew, kurtosis
from skimage.feature import graycomatrix, graycoprops
from fastapi import APIRouter, File, Form, HTTPException, UploadFile


router = APIRouter(prefix="/api/pipeline1", tags=["Pipeline 1"])

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT / "pcos_model_artifacts" / "pipeline1"
RECOVERED_DIR = ARTIFACT_DIR / "recovered_local"

FEATURES = joblib.load(ARTIFACT_DIR / "final_features.joblib")
SCALER = joblib.load(ARTIFACT_DIR / "scaler.joblib")

MODELS = {
    name: joblib.load(RECOVERED_DIR / f"{name}.joblib")
    for name in ["meta_des", "knora_e", "knora_u"]
}

CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def image_to_data_url(image):
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode preprocessing stage.")
    encoded = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def preprocess_image_bytes(image_bytes):
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError("The uploaded file is not a readable image.")

    gray = cv2.resize(image, (224, 224))
    clahe_img = CLAHE.apply(gray)

    threshold_img = cv2.adaptiveThreshold(
        clahe_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    flipped_clahe = cv2.flip(clahe_img, 1)
    flipped_threshold = cv2.flip(threshold_img, 1)

    height, width = flipped_clahe.shape
    matrix = cv2.getRotationMatrix2D(
        (width // 2, height // 2), 10, 1.0
    )

    rotated_clahe = cv2.warpAffine(
        flipped_clahe, matrix, (width, height),
        borderMode=cv2.BORDER_REFLECT
    )
    rotated_threshold = cv2.warpAffine(
        flipped_threshold, matrix, (width, height),
        borderMode=cv2.BORDER_REFLECT
    )

    stages = [
        {
            "step": 1,
            "name": "Original image",
            "description": "Uploaded ultrasound image",
            "image": image_to_data_url(image),
        },
        {
            "step": 2,
            "name": "Grayscale and resize",
            "description": "Convert to grayscale and resize to 224 × 224",
            "image": image_to_data_url(gray),
        },
        {
            "step": 3,
            "name": "CLAHE enhancement",
            "description": "Enhance local image contrast",
            "image": image_to_data_url(clahe_img),
        },
        {
            "step": 4,
            "name": "Adaptive threshold",
            "description": "Create a binary threshold image",
            "image": image_to_data_url(threshold_img),
        },
        {
            "step": 5,
            "name": "Horizontal flip",
            "description": "Flip the CLAHE and threshold images",
            "image": image_to_data_url(flipped_clahe),
        },
        {
            "step": 6,
            "name": "Flipped threshold",
            "description": "Threshold image after horizontal flipping",
            "image": image_to_data_url(flipped_threshold),
        },
        {
            "step": 7,
            "name": "Rotated CLAHE image",
            "description": "Rotate the flipped CLAHE image by +10°",
            "image": image_to_data_url(rotated_clahe),
        },
        {
            "step": 8,
            "name": "Rotated threshold",
            "description": "Rotate the flipped threshold image by +10°",
            "image": image_to_data_url(rotated_threshold),
        },
    ]

    return {
        "gray": gray,
        "clahe": clahe_img,
        "threshold": threshold_img,
        "flipped_clahe": flipped_clahe,
        "flipped_threshold": flipped_threshold,
        "rotated_clahe": rotated_clahe,
        "rotated_threshold": rotated_threshold,
    }, stages


def extract_features(preprocessed):
    image = preprocessed["rotated_clahe"]
    threshold = preprocessed["rotated_threshold"]
    pixels = image.astype(np.float32).ravel()

    glcm_image = (image / 8).astype(np.uint8)
    glcm = graycomatrix(
        glcm_image,
        distances=[1],
        angles=[0],
        levels=32,
        symmetric=True,
        normed=True,
    )

    contours, _ = cv2.findContours(
        threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    areas = [cv2.contourArea(c) for c in contours]
    total_pixels = threshold.shape[0] * threshold.shape[1]

    values = {
        "mean_intensity": float(np.mean(pixels)),
        "std_intensity": float(np.std(pixels)),
        "variance_intensity": float(np.var(pixels)),
        "median_intensity": float(np.median(pixels)),
        "min_intensity": float(np.min(pixels)),
        "max_intensity": float(np.max(pixels)),
        "skewness_intensity": float(skew(pixels)),
        "kurtosis_intensity": float(kurtosis(pixels)),
        "glcm_contrast": float(graycoprops(glcm, "contrast")[0, 0]),
        "glcm_dissimilarity": float(graycoprops(glcm, "dissimilarity")[0, 0]),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity")[0, 0]),
        "glcm_energy": float(graycoprops(glcm, "energy")[0, 0]),
        "glcm_correlation": float(graycoprops(glcm, "correlation")[0, 0]),
        "glcm_asm": float(graycoprops(glcm, "ASM")[0, 0]),
        "edge_density": float(np.mean(cv2.Canny(image, 100, 200) > 0)),
        "num_contours": int(len(contours)),
        "foreground_area_ratio": float(np.mean(threshold > 0)),
        "largest_contour_area": float(max(areas, default=0.0)),
        "largest_contour_area_ratio": float(max(areas, default=0.0) / total_pixels),
        "largest_contour_perimeter": float(
            cv2.arcLength(contours[int(np.argmax(areas))], True)
        ) if areas and max(areas) > 0 else 0.0,
        "largest_contour_circularity": 0.0,
        "mean_contour_area": float(np.mean(areas)) if areas else 0.0,
    }

    if areas and max(areas) > 0:
        largest = contours[int(np.argmax(areas))]
        perimeter = cv2.arcLength(largest, True)
        area = max(areas)
        values["largest_contour_circularity"] = (
            float(4 * np.pi * area / (perimeter ** 2))
            if perimeter > 0 else 0.0
        )

    # Match the exact feature names and order saved with Pipeline 1.
    selected = {
        name: float(values[name]) for name in FEATURES
    }
    selected_array = np.asarray(
        [selected[name] for name in FEATURES], dtype=np.float64
    )

    if not np.isfinite(selected_array).all():
        raise ValueError("Feature extraction produced non-finite values.")

    return selected, selected_array.reshape(1, -1)


@router.get("/health")
def pipeline1_health():
    return {
        "status": "ok",
        "pipeline": "Pipeline 1 - Disease Features + Dynamic Ensemble Selection",
        "models_loaded": list(MODELS.keys()),
        "feature_count": len(FEATURES),
        "feature_names": FEATURES,
    }


@router.post("/predict-image")
async def predict_pipeline1_image(
    file: UploadFile = File(...),
    model_name: str = Form("meta_des"),
):
    allowed_types = {"image/png", "image/jpeg", "image/webp"}

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Upload a PNG, JPEG, or WebP ultrasound image.",
        )

    if model_name not in MODELS:
        raise HTTPException(
            status_code=400,
            detail="model_name must be meta_des, knora_e, or knora_u.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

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

        preprocessed, stages = preprocess_image_bytes(image_bytes)
        disease_features, feature_array = extract_features(preprocessed)
        scaled_features = SCALER.transform(feature_array)

        model = MODELS[model_name]
        prediction = int(np.asarray(model.predict(scaled_features)).ravel()[0])

        if prediction not in (0, 1):
            raise ValueError(f"Unexpected predicted label: {prediction}")

        return {
            "pipeline": "pipeline1",
            "model_name": model_name,
            "prediction": prediction,
            "predicted_class": "PCOS" if prediction == 0 else "Non-PCOS",
            "class_mapping": {"0": "PCOS", "1": "Non-PCOS"},
            "features_extracted": len(FEATURES),
            "feature_names": FEATURES,
            "disease_features": disease_features,
            "preprocessing_stages": stages,
            "evaluation_metrics": None,
            "metrics_notice": (
                "Accuracy, F1-score, ROC-AUC, and confusion matrix are "
                "dataset-level held-out evaluation results, not measurements "
                "from this single uploaded image."
            ),
            "research_notice": (
                "Research prototype only; this result is not a clinical "
                "diagnosis and must not replace professional medical assessment."
            ),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline 1 prediction failed: {str(exc)}",
        ) from exc
