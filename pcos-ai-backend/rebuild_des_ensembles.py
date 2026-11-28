
from pathlib import Path
import joblib
import numpy as np
import xgboost as xgb
import sklearn
import deslib

from deslib.des import KNORAE, KNORAU, METADES

# --------------------------------------------------
# Paths
# --------------------------------------------------
ARTIFACTS = Path(r"C:\Users\Hp\PCOS_Quantum\pcos_model_artifacts")
OUTPUT = ARTIFACTS / "ensemble_rebuilt_local"
OUTPUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load saved DSEL data
# --------------------------------------------------
X_dsel = np.load(
    ARTIFACTS / "dsel_reconstruction_data" / "X_dsel_scaled.npy"
)
y_dsel = np.load(
    ARTIFACTS / "dsel_reconstruction_data" / "y_dsel.npy"
).ravel()

assert X_dsel.shape == (794, 784), X_dsel.shape
assert len(y_dsel) == 794, len(y_dsel)

print("DSEL:", X_dsel.shape, y_dsel.shape)

# --------------------------------------------------
# Load the 10 base classifiers in ORIGINAL order
# Index 3 is XGBoost, loaded from JSON
# --------------------------------------------------
pool = [
    joblib.load(ARTIFACTS / "random_forest.joblib"),       # 0
    joblib.load(ARTIFACTS / "svm.joblib"),                 # 1
    joblib.load(ARTIFACTS / "gradient_boosting.joblib"),   # 2
]

xgb_model = xgb.XGBClassifier()
xgb_model.load_model(str(ARTIFACTS / "xgboost_recovered.json"))
pool.append(xgb_model)                                    # 3

pool.extend([
    joblib.load(ARTIFACTS / "lightgbm.joblib"),            # 4
    joblib.load(ARTIFACTS / "catboost.joblib"),            # 5
    joblib.load(ARTIFACTS / "mlp.joblib"),                 # 6
    joblib.load(ARTIFACTS / "extra_trees.joblib"),         # 7
    joblib.load(ARTIFACTS / "logistic_regression.joblib"), # 8
    joblib.load(ARTIFACTS / "adaboost.joblib"),            # 9
])

assert len(pool) == 10
print("Loaded base classifiers:")
for i, model in enumerate(pool):
    print(i, type(model).__name__)

# --------------------------------------------------
# Check feature counts and prediction compatibility
# --------------------------------------------------
for i, model in enumerate(pool):
    prediction = model.predict(X_dsel[:2])
    assert len(prediction) == 2, f"Unexpected output from pool index {i}"
    print(f"Base model {i}: prediction check passed")

# --------------------------------------------------
# Fit DESlib selection/meta structures using DSEL
# This does NOT retrain the base classifiers.
# --------------------------------------------------
ensemble_specs = {
    "meta_des": METADES(pool_classifiers=pool, k=7),
    "knora_e": KNORAE(pool_classifiers=pool, k=7),
    "knora_u": KNORAU(pool_classifiers=pool, k=7),
}

for name, ensemble in ensemble_specs.items():
    print(f"\nFitting {name} on DSEL...")
    ensemble.fit(X_dsel, y_dsel)

    output_path = OUTPUT / f"{name}_rebuilt.joblib"
    joblib.dump(ensemble, output_path)

    # Verify the newly saved artifact can be loaded
    check = joblib.load(output_path)
    sample_predictions = check.predict(X_dsel[:5])

    print("Saved:", output_path)
    print("Reload check: PASS")
    print("Sample predictions:", sample_predictions.tolist())

print("\nReconstruction completed.")
print("Versions:")
print("scikit-learn:", sklearn.__version__)
print("XGBoost:", xgb.__version__)
print("DESlib:", deslib.__version__)
