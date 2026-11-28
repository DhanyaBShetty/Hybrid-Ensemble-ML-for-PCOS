import { useRef, useState } from "react";
import "./UltrasoundAnalysis.css";

const API_URL = "https://hybrid-ensemble-ml-for-pcos.onrender.com/api/predict-image";

const workflowStages = [
  {
    title: "Image preprocessing",
    description: "Image enhancement and resizing",
  },
  {
    title: "Quantum features",
    description: "49 patches · 16 features per patch",
  },
  {
    title: "Feature scaling",
    description: "Saved research scaler",
  },
  {
    title: "Classification",
    description: "Meta-DES model",
  },
];

function formatPercentage(value) {
  const percentage = Number(value) * 100;
  return Number.isFinite(percentage) ? percentage.toFixed(2) : "—";
}

function UltrasoundAnalysis() {
  const fileInputRef = useRef(null);

  const [image, setImage] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  function handleFile(file) {
    setError("");
    setResult(null);

    if (!file) return;

    if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      setError("Please select a PNG, JPG, or WebP image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image size must be 10 MB or less.");
      return;
    }

    const reader = new FileReader();

    reader.onload = () => {
      setImage({
        file,
        name: file.name,
        size: (file.size / (1024 * 1024)).toFixed(2),
        preview: reader.result,
      });
    };

    reader.onerror = () => {
      setError("Could not read this image. Please try again.");
    };

    reader.readAsDataURL(file);
  }

  async function analyzeImage() {
    if (!image?.file || loading) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", image.file);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      const data = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          data?.detail ||
            data?.message ||
            `Analysis failed (${response.status}).`
        );
      }

      if (
        !data ||
        !data.predicted_class ||
        !data.probabilities
      ) {
        throw new Error(
          "The backend response is missing prediction information."
        );
      }

      setResult(data);
    } catch (err) {
      if (err instanceof TypeError) {
        setError(
          "Cannot connect to the Python backend. Make sure FastAPI is running at http://127.0.0.1:8000."
        );
      } else {
        setError(
          err.message || "Unable to analyze this image. Please try again."
        );
      }
    } finally {
      setLoading(false);
    }
  }

  function removeImage() {
    setImage(null);
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  // Preprocessing stages returned by the backend.
  const preprocessingStages = Array.isArray(result?.preprocessing_stages)
    ? result.preprocessing_stages
    : [];

  // Keep the patch-grid image separate from the nine preprocessing stages.
  const quantumPatchVisualization =
    result?.quantum_patch_visualization || null;

  const quantumDetails = result?.quantum_details || {};

  // Match backend stage names to the required display order.
  function getPreprocessingOrder(stageName) {
    const name = (stageName || "").toLowerCase().trim();

    if (name.includes("original")) return 1;
    if (name.includes("horizontal flip")) return 2;
    if (name.includes("flipped threshold")) return 3;
    if (name.includes("grayscale") || name.includes("gray")) return 4;
    if (name.includes("clahe")) return 5;
    if (name.includes("adaptive threshold")) return 6;
    if (name.includes("rotated threshold")) return 8;
    if (name.includes("rotated") || name.includes("rotation")) return 7;
    if (name.includes("quantum input")) return 9;

    return 999;
  }

  const orderedPreprocessingStages = [...preprocessingStages]
    .filter((stage) => {
      const name = (stage?.name || "").toLowerCase();
      return !name.includes("patch");
    })
    .sort(
      (a, b) =>
        getPreprocessingOrder(a?.name) -
        getPreprocessingOrder(b?.name)
    );

  return (
    <main className="analysis-page">
      <div className="analysis-heading">
        <div>
          <p className="analysis-eyebrow">
            IMAGE WORKSPACE / PCOS CLASSIFICATION
          </p>
          <h1>
            Ultrasound Analysis<span>.</span>
          </h1>
          <p className="analysis-subtitle">
            Upload an ultrasound image to run the research model.
          </p>
        </div>

        <div className="analysis-status">
          <span />
          Image workspace
        </div>
      </div>

      <section className="analysis-info">
        <div className="info-symbol">✧</div>
        <div>
          <h2>From image to intelligent analysis</h2>
          <p>
            Explore the image preprocessing stages, quantum-derived
            features, feature scaling, and classification workflow.
          </p>
        </div>
      </section>

      <section className="upload-layout">
        <div className="upload-card">
          <div className="upload-card-heading">
            <div>
              <h2>Upload ultrasound image</h2>
              <p>Select an image from your device to preview it.</p>
            </div>
            <div className="upload-icon">↑</div>
          </div>

          {!image ? (
            <button
              type="button"
              className="drop-zone"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(event) => event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault();
                handleFile(event.dataTransfer.files?.[0]);
              }}
            >
              <span className="drop-icon">↑</span>
              <strong>Drop your image here</strong>
              <span className="drop-description">
                or click to browse files
              </span>
              <span className="file-types">PNG · JPG · WEBP</span>
            </button>
          ) : (
            <div className="image-preview">
              <img
                src={image.preview}
                alt="Uploaded ultrasound preview"
              />
              <div className="image-overlay">
                <span>IMAGE PREVIEW</span>
                <button
                  type="button"
                  onClick={removeImage}
                  disabled={loading}
                >
                  Remove image ×
                </button>
              </div>
            </div>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            hidden
            onChange={(event) =>
              handleFile(event.target.files?.[0])
            }
          />

          {error && (
            <p className="upload-error" role="alert">
              {error}
            </p>
          )}

          {image && (
            <>
              <div className="file-details">
                <div className="file-thumbnail">IMG</div>
                <div className="file-description">
                  <strong>{image.name}</strong>
                  <span>{image.size} MB · Image loaded</span>
                </div>
                <span className="file-check">✓</span>
              </div>

              <button
                type="button"
                className="analyze-button"
                onClick={analyzeImage}
                disabled={loading}
              >
                {loading
                  ? "Analyzing image..."
                  : result
                    ? "Analyze again"
                    : "Analyze ultrasound"}
              </button>
            </>
          )}

          {loading && (
            <p className="analysis-progress" role="status">
              Processing the image and extracting quantum features.
              This may take a little time.
            </p>
          )}

          {result && (
            <section
              className="prediction-result"
              aria-live="polite"
            >
              <p className="analysis-eyebrow">MODEL OUTPUT</p>

              <h2>
                Predicted class:{" "}
                <span>{result.predicted_class}</span>
              </h2>

              <div className="probability-row">
                <span>PCOS</span>
                <strong>
                  {formatPercentage(result.probabilities.PCOS)}%
                </strong>
              </div>

              <div
                className="probability-track"
                role="progressbar"
                aria-label="PCOS probability"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={
                  Number(result.probabilities.PCOS) * 100
                }
              >
                <div
                  className="probability-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.max(
                        0,
                        Number(result.probabilities.PCOS) * 100
                      )
                    )}%`,
                  }}
                />
              </div>

              <div className="probability-row">
                <span>Non-PCOS</span>
                <strong>
                  {formatPercentage(
                    result.probabilities["Non-PCOS"]
                  )}
                  %
                </strong>
              </div>

              <div
                className="probability-track"
                role="progressbar"
                aria-label="Non-PCOS probability"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={
                  Number(result.probabilities["Non-PCOS"]) * 100
                }
              >
                <div
                  className="probability-fill non-pcos-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.max(
                        0,
                        Number(
                          result.probabilities["Non-PCOS"]
                        ) * 100
                      )
                    )}%`,
                  }}
                />
              </div>

              <p className="features-count">
                Features extracted: {result.features_extracted}
              </p>

              <p className="research-disclaimer">
                {result.research_notice ||
                  "Research prototype only; this is not a clinical diagnosis."}
              </p>
            </section>
          )}

          <div className="upload-footnote">
            <span>ⓘ</span>
            <p>
              This tool is for research demonstration only and cannot
              diagnose PCOS or replace professional medical evaluation.
            </p>
          </div>
        </div>

        <aside className="workflow-card">
          <div className="workflow-heading">
            <h2>Analysis workflow</h2>
            <span>4 STAGES</span>
          </div>

          {workflowStages.map((stage, index) => (
            <div className="workflow-item" key={stage.title}>
              <div className="workflow-number">
                {String(index + 1).padStart(2, "0")}
              </div>

              <div>
                <strong>{stage.title}</strong>
                <p>{stage.description}</p>
              </div>

              <span
                className={
                  result
                    ? "workflow-complete"
                    : loading && index === 3
                      ? "workflow-active"
                      : "workflow-pending"
                }
              >
                {result ? "✓" : loading && index === 3 ? "…" : "○"}
              </span>
            </div>
          ))}

          <div className="workflow-notice">
            <span>✦</span>
            <p>
              {result
                ? "The backend returned a prediction. Review it as research output only."
                : loading
                  ? "The model is processing your image."
                  : "Upload an image and select Analyze ultrasound to run the connected Python model."}
            </p>
          </div>
        </aside>
      </section>

      {/* Actual preprocessing images returned by FastAPI */}
      {result && (
        <section className="preprocessing-section">
          <div className="preprocessing-heading">
            <p className="analysis-eyebrow">
              MODEL PIPELINE / IMAGE TRANSFORMATION
            </p>
            <h2>Image preprocessing stages</h2>
            <p>
              These images are supplied by the backend for the image
              you just analyzed.
            </p>
          </div>

          {orderedPreprocessingStages.length > 0 ? (
            <div className="preprocessing-grid">
              {orderedPreprocessingStages.map((stage, index) => (
                <article
                  className="preprocessing-card"
                  key={`${stage.step ?? index}-${stage.name ?? index}`}
                >
                  <div className="preprocessing-card-top">
                    <span className="preprocessing-number">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span className="preprocessing-tag">
                      STAGE {index + 1}
                    </span>
                  </div>

                  {stage.image ? (
                    <img
                      className="preprocessing-image"
                      src={stage.image}
                      alt={stage.name || `Preprocessing stage ${index + 1}`}
                      loading="lazy"
                    />
                  ) : (
                    <div className="preprocessing-image-missing">
                      Image not provided by backend
                    </div>
                  )}

                  <div className="preprocessing-card-content">
                    <h3>{stage.name || `Stage ${index + 1}`}</h3>
                    <p>
                      {stage.description ||
                        "Processing step returned by the backend."}
                    </p>
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <div className="preprocessing-empty">
              <h3>Preprocessing images are not available</h3>
              <p>
                The prediction succeeded, but the API response did not
                include a non-empty preprocessing_stages array.
                Check the backend response before changing the frontend.
              </p>
            </div>
          )}

          <div className="quantum-summary">
            <div>
              <span className="quantum-summary-label">
                QUANTUM FEATURE EXTRACTION
              </span>

              <h3>Quantum feature vector generated</h3>

              <p>
                The quantum circuit extracted{" "}
                <strong>{result.features_extracted ?? 784}</strong>{" "}
                features from the ultrasound image.
              </p>

              <p>
                {quantumDetails.patch_count ?? 49} non-overlapping patches
                {" · "}
                {quantumDetails.patch_size ?? "4 x 4"} pixels per patch
                {" · "}
                {quantumDetails.features_per_patch ?? 16} features per patch
              </p>
            </div>

            <div className="quantum-feature-count">
              <strong>{result.features_extracted ?? 784}</strong>
              <span>Quantum features</span>
            </div>
          </div>

          {quantumPatchVisualization && (
            <div className="quantum-patch-section">
              <h3>49 Non-overlapping Quantum Patches</h3>

              <p>
                The 28 × 28 quantum input is divided into 49
                non-overlapping patches of 4 × 4 pixels.
              </p>

              <div className="quantum-patch-image-container">
                <img
                  src={quantumPatchVisualization}
                  alt="Visualization of 49 non-overlapping quantum patches"
                  className="quantum-patch-image"
                  loading="lazy"
                />
              </div>
            </div>
          )}
        </section>
      )}
    </main>
  );
}

export default UltrasoundAnalysis;
