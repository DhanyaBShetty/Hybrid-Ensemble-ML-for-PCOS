
from pathlib import Path
import joblib

MODEL_DIR = Path(__file__).resolve().parent.parent / "pcos_model_artifacts"

print("Model directory:", MODEL_DIR)
print("Directory exists:", MODEL_DIR.exists())

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

for path in sorted(MODEL_DIR.glob("*.joblib")):
    print(f"\nChecking: {path.name}")
    try:
        model = joblib.load(path)
        print("  Type:", type(model).__module__ + "." + type(model).__name__)

        if hasattr(model, "n_features_in_"):
            print("  Expected input features:", model.n_features_in_)

        if hasattr(model, "classes_"):
            print("  Classes:", model.classes_)

        if hasattr(model, "estimators_"):
            print("  Number of estimators:", len(model.estimators_))

    except Exception as exc:
        print("  LOAD ERROR:", type(exc).__name__, str(exc))
