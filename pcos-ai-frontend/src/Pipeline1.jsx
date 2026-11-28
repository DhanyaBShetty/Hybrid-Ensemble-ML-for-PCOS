
import { useState } from "react";
import "./Pipeline1.css";

const API_URL = "https://hybrid-ensemble-ml-for-pcos-1.onrender.com/api/pipeline1/predict-image";

const WORKFLOW_STEPS = [
  {
    title: "Upload ultrasound",
    description: "Select the ultrasound image.",
    section: "upload",
  },
  {
    title: "Image preprocessing",
    description: "Review preprocessing stages returned by the API.",
    section: "preprocessing",
  },
  {
    title: "Disease feature extraction",
    description: "Inspect the extracted disease features.",
    section: "features",
  },
  {
    title: "Dynamic ensemble selection",
    description: "Review Meta-DES, KNORA-E and KNORA-U availability.",
    section: "models",
  },
  {
    title: "Final prediction",
    description: "View the predicted class returned by the backend.",
    section: "prediction",
  },
];

export default function Pipeline1() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function handleImageChange(event) {
    const file = event.target.files?.[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid ultrasound image.");
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
  }

  async function handlePrediction(event) {
    event.preventDefault();

    if (!image) {
      setError("Please upload an ultrasound image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", image);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || data.message || "Prediction failed."
        );
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message ||
          "Could not connect to the Ultrasound Analysis backend."
      );
    } finally {
      setLoading(false);
    }
  }

  function formatFeatureName(name) {
    return name
      .replaceAll("_", " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  function formatValue(value) {
    if (typeof value === "number") {
      return value.toFixed(5);
    }

    if (value === null || value === undefined) {
      return "—";
    }

    return String(value);
  }

const stages = result?.preprocessing_stages || [];

// Display preprocessing stages in the required order.
const stageOrder = {
  "original image": 1,
  "horizontal flip": 2,
  "flipped threshold": 3,
  "grayscale and resize": 4,
  "clahe enhancement": 5,
  "adaptive threshold": 6,
  "rotated clahe image": 7,
  "rotated threshold": 8,
};

const sortedStages = [...stages].sort((a, b) => {
  const orderA = stageOrder[a.name?.toLowerCase()] ?? 999;
  const orderB = stageOrder[b.name?.toLowerCase()] ?? 999;

  return orderA - orderB;
});

const features = result?.disease_features || {};
const featureEntries = Object.entries(features);

  const workflowComplete = {
    upload: Boolean(image),
    preprocessing: Boolean(result && stages.length > 0),
    features: Boolean(result && featureEntries.length > 0),
    models: Boolean(result && result.model_name),
    prediction: Boolean(
      result &&
        result.predicted_class !== null &&
        result.predicted_class !== undefined
    ),
  };

  const completedCount = WORKFLOW_STEPS.filter(
    (step) => workflowComplete[step.section]
  ).length;

  return (
    <div className="p1-page">
      <header className="p1-header">
        <div>
          <p className="p1-eyebrow">ULTRASOUND ANALYSIS</p>
          <h1>Ultrasound Analysis — Disease Features + DES</h1>
          <p className="p1-description">
            Ultrasound preprocessing, handcrafted disease feature
            extraction, and dynamic ensemble prediction.
          </p>
        </div>

        <span className="p1-status">Research Pipeline</span>
      </header>

      <div className="p1-workspace">
        <main className="p1-main-content">
          <section className="p1-panel" id="p1-upload">
            <h2>1. Upload Ultrasound Image</h2>
            <p>
              Select an ultrasound image to run it through the
              Pipeline 1 backend.
            </p>

            <form onSubmit={handlePrediction}>
              <label className="p1-upload">
                <span className="p1-upload-icon">＋</span>
                <strong>Choose an ultrasound image</strong>
                <span>
                  Supported image formats depend on the backend
                </span>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleImageChange}
                />
              </label>

              {preview && (
                <div className="p1-preview">
                  <img src={preview} alt="Uploaded ultrasound" />
                  <p>{image?.name}</p>
                </div>
              )}

              <button
                className="p1-button"
                type="submit"
                disabled={!image || loading}
              >
                {loading ? "Analyzing image..." : "Run Ultrasound Analysis"}
              </button>
            </form>

            {error && (
              <p className="p1-error" role="alert">
                {error}
              </p>
            )}
          </section>

          {loading && (
            <section className="p1-panel" aria-live="polite">
              <h2>Analysis in progress</h2>
              <p>
                The backend is processing the image. Please wait for
                the prediction response.
              </p>
            </section>
          )}

          {result && (
            <>
              <section className="p1-panel" id="p1-prediction">
                <h2>2. Prediction Result</h2>

                <div className="p1-result-grid">
                  <div className="p1-result-card">
                    <span>Predicted class</span>
                    <strong>{result.predicted_class ?? "—"}</strong>
                  </div>

                  <div className="p1-result-card">
                    <span>Selected model</span>
                    <strong>{result.model_name ?? "—"}</strong>
                  </div>

                  <div className="p1-result-card">
                    <span>Features extracted</span>
                    <strong>
                      {result.features_extracted ?? featureEntries.length}
                    </strong>
                  </div>
                </div>

                <p className="p1-note">
                  This is a model prediction for the uploaded image,
                  not a clinical diagnosis. Dataset-level accuracy,
                  F1-score, ROC-AUC, and confusion matrices are not
                  inferred from this single image.
                </p>
              </section>

              <section className="p1-panel" id="p1-preprocessing">
                <h2>3. Preprocessing Stages</h2>
                <p>
                  These are the stages and images returned by the backend.
                  The exact labels follow the API response.
                </p>

                {stages.length > 0 ? (
                  <div className="p1-stage-grid">
                    {sortedStages.map((stage, index) => {
                      const label =
                        typeof stage === "object"
                          ? stage.name ||
                            stage.stage ||
                            stage.label ||
                            `Stage ${index + 1}`
                          : `Stage ${index + 1}`;

                      const imageData =
                        typeof stage === "object"
                          ? stage.image ||
                            stage.image_base64 ||
                            stage.image_data ||
                            stage.data
                          : null;

                      const source =
                        typeof imageData === "string" &&
                        imageData.startsWith("data:")
                          ? imageData
                          : typeof imageData === "string"
                            ? `data:image/png;base64,${imageData}`
                            : null;

                      return (
                        <div className="p1-stage-card" key={index}>
                          <h3>{label}</h3>
                          {source ? (
                            <img src={source} alt={label} />
                          ) : (
                            <p>
                              Stage details returned by the API.
                            </p>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p>
                    No preprocessing stage images were returned for
                    this prediction.
                  </p>
                )}
              </section>

              <section className="p1-panel" id="p1-features">
                <h2>4. Extracted Disease Features</h2>
                <p>
                  The following values are returned by the Pipeline 1
                  feature extraction endpoint.
                </p>

                {featureEntries.length > 0 ? (
                  <div className="p1-table-wrap">
                    <table className="p1-table">
                      <thead>
                        <tr>
                          <th>Feature</th>
                          <th>Extracted value</th>
                        </tr>
                      </thead>
                      <tbody>
                        {featureEntries.map(([name, value]) => (
                          <tr key={name}>
                            <td>{formatFeatureName(name)}</td>
                            <td>{formatValue(value)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p>No disease feature values were returned.</p>
                )}
              </section>

              <section className="p1-panel" id="p1-models">
                <h2>5. Dynamic Ensemble Models</h2>
                <p>
                  Pipeline 1 supports Meta-DES, KNORA-E, and KNORA-U
                  in the backend. The selected model returned for this
                  prediction is shown below.
                </p>

                <div className="p1-model-grid">
                  {["meta_des", "knora_e", "knora_u"].map((model) => (
                    <div className="p1-model-card" key={model}>
                      <span>
                        {model.replaceAll("_", "-").toUpperCase()}
                      </span>
                      <strong>
                        {result.model_name === model
                          ? "Selected for this prediction"
                          : "Available in backend"}
                      </strong>
                    </div>
                  ))}
                </div>

                <p className="p1-note">
                  Other model predictions and confidence values will
                  only be displayed when the backend returns them.
                  Model availability does not mean each model was run
                  for this particular image.
                </p>
              </section>
            </>
          )}
        </main>

        <aside className="p1-workflow" aria-label="Analysis workflow">
          <div className="p1-workflow-heading">
            <p className="p1-eyebrow">LIVE WORKFLOW</p>
            <h2>Analysis Steps</h2>
            <p>
              {completedCount} of {WORKFLOW_STEPS.length} steps
              have visible completion evidence.
            </p>
            <div
              className="p1-progress-track"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={WORKFLOW_STEPS.length}
              aria-valuenow={completedCount}
              aria-label="Workflow progress"
            >
              <span
                style={{
                  width: `${(completedCount / WORKFLOW_STEPS.length) * 100}%`,
                }}
              />
            </div>
          </div>

          <div className="p1-workflow-list">
            {WORKFLOW_STEPS.map((step, index) => {
              const complete = workflowComplete[step.section];
              const current =
                !complete &&
                (loading ||
                  (index === 0 && !image) ||
                  (index > 0 && Boolean(image) && !result));

              return (
                <div
                  className={[
                    "p1-workflow-step",
                    complete ? "is-complete" : "",
                    current ? "is-current" : "",
                  ]
                    .filter(Boolean)
                    .join(" ")}
                  key={step.section}
                >
                  <div className="p1-workflow-marker">
                    {complete ? "✓" : index + 1}
                  </div>

                  <div className="p1-workflow-copy">
                    <h3>{step.title}</h3>
                    <p>{step.description}</p>
                    <span className="p1-workflow-state">
                      {complete
                        ? "Evidence received"
                        : current
                          ? loading
                            ? "Processing"
                            : index === 0 && !image
                              ? "Waiting for image"
                              : "Awaiting result"
                          : "Not confirmed"}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>

          <p className="p1-workflow-note">
            The workflow reflects the available upload and API response.
            It does not independently verify internal backend operations.
          </p>
        </aside>
      </div>
    </div>
  );
}
