import { useEffect, useRef } from "react";
import mermaid from "mermaid";
import "./AboutResearch.css";

mermaid.initialize({
  startOnLoad: false,
  theme: "base",
  securityLevel: "strict",
  themeVariables: {
    primaryColor: "#f0ebff",
    primaryTextColor: "#352b54",
    primaryBorderColor: "#b8a3ed",
    lineColor: "#9884c9",
    secondaryColor: "#e8f5ee",
    tertiaryColor: "#fff1e8",
    fontFamily: "DM Sans, sans-serif",
    fontSize: "13px",
  },
});

const ultrasoundFlowchart = `
flowchart TD
    A(["Ultrasound image"]) --> B["Image preprocessing"]
    B --> C["Disease-related feature extraction"]
    C --> D["Feature dataset"]
    D --> E["Select 15 features"]
    E --> F["Scale features using fitted StandardScaler"]
    F --> G["Train / evaluate classical classifiers"]
    G --> H["Build classifier pool and DSEL set"]
    H --> I["Dynamic Ensemble Selection: Meta-DES"]
    I --> J["PCOS / Non-PCOS prediction"]
    J --> K["Accuracy, precision, recall, F1, ROC-AUC"]
    K --> L["Confusion matrix and result review"]
    classDef input fill:#f0ebff,stroke:#a993e8,color:#352b54
    classDef process fill:#f6f3ff,stroke:#c1b1eb,color:#352b54
    classDef output fill:#e7f6ed,stroke:#8dc8a5,color:#245a40
    class A input
    class B,C,D,E,F,G,H,I process
    class J,K,L output
`;

const quantumFlowchart = `
flowchart TD
    A(["Ultrasound image"]) --> B["Preprocess and resize to 28 × 28"]
    B --> C["Divide into 49 patches of 4 × 4 pixels"]
    C --> D["Encode 16 values into a 16-qubit circuit"]
    D --> E["Quantum circuit transformations"]
    E --> F["Measure Pauli-Z expectations"]
    F --> G["16 features per patch"]
    G --> H["Concatenate 49 patch vectors"]
    H --> I["784 quantum-derived features per image"]
    I --> J["Scale features and apply classical classifiers"]
    J --> K["Dynamic Ensemble Selection: Meta-DES"]
    K --> L["PCOS / Non-PCOS prediction"]
    L --> M["Evaluate classification metrics"]
    classDef input fill:#f0ebff,stroke:#a993e8,color:#352b54
    classDef process fill:#f6f3ff,stroke:#c1b1eb,color:#352b54
    classDef output fill:#e7f6ed,stroke:#8dc8a5,color:#245a40
    class A input
    class B,C,D,E,F,G,H,I,J,K process
    class L,M output
`;

function Flowchart({ definition, chartClass = "" }) {
  const containerRef = useRef(null);

  useEffect(() => {
    let cancelled = false;

    async function renderChart() {
      try {
        const id = `research-flow-${Math.random().toString(36).slice(2, 10)}`;
        const { svg, bindFunctions } = await mermaid.render(id, definition);

        if (!cancelled && containerRef.current) {
          containerRef.current.innerHTML = svg;
          bindFunctions?.(containerRef.current);
        }
      } catch (error) {
        if (!cancelled && containerRef.current) {
          containerRef.current.textContent =
            "The flowchart could not be rendered. Please check the Mermaid syntax and restart the development server.";
        }
        console.error("Research flowchart rendering failed:", error);
      }
    }

    renderChart();

    return () => {
      cancelled = true;
    };
  }, [definition]);

  return <div className={`research-flowchart ${chartClass}`} ref={containerRef} />;
}

function ExportFlowchartButton({ selector, filename }) {
  function exportSvg() {
    const svg = document.querySelector(`${selector} svg`);
    if (!svg) return;

    const clone = svg.cloneNode(true);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const blob = new Blob([clone.outerHTML], {
      type: "image/svg+xml;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <button type="button" onClick={exportSvg}>
      Export SVG ↓
    </button>
  );
}

function AboutResearch() {
  return (
    <main className="research-page">
      <header className="research-header">
        <p className="research-eyebrow">PROJECT DOCUMENTATION</p>
        <h1>About the Research<span>.</span></h1>
        <p>
          Two machine-learning approaches for PCOS classification from ovarian
          ultrasound images, with ultrasound image-based classification as the
          primary approach and quantum feature-based classification as the
          complementary experimental approach.
        </p>
      </header>

      <section className="research-hero">
        <span className="research-tag">RESEARCH PROJECT</span>
        <h2>Hybrid Ensemble  Machine Learning for Enhanced PCOS Classification</h2>
        <p>
          This project studies two ways of representing ultrasound images for
          PCOS classification. The primary method extracts disease-related
          image features and uses classical machine learning with Dynamic
          Ensemble Selection. The second method explores quantum-circuit-derived
          features before classical classification and ensemble selection.
        </p>
        <div className="research-facts">
          <div><strong>3,968</strong><span>Cleaned dataset images</span></div>
          <div><strong>15</strong><span>Selected features in the reduced-feature method</span></div>
          <div><strong>784</strong><span>Quantum features per image</span></div>
        </div>
      </section>

      <section className="research-section">
        <h2>01. Research overview and problem statement</h2>
        <p>
          Polycystic ovary syndrome (PCOS) is a complex endocrine condition.
          This project investigates whether image-processing and machine-learning
          methods can classify ovarian ultrasound images into PCOS and Non-PCOS
          categories. Ultrasound images can vary in contrast, texture, shape,
          quality, and acquisition conditions, so a model's performance needs
          to be evaluated carefully rather than inferred from a few examples.
        </p>
        <p>
          The research compares two feature strategies: (1) a conventional
          disease-related feature representation and (2) a quantum-circuit-based
          feature representation. Both approaches use classical classifiers
          and dynamic ensemble selection in the recorded experiments.
        </p>
      </section>

      <section className="research-section">
        <h2>02. Method 1 — Ultrasound Image-Based Classification</h2>
        <p>
          <strong>This is the primary approach in the current application.</strong>
          It represents each ultrasound image using disease-related numerical
          features, then evaluates multiple classical classifiers and uses
          Dynamic Ensemble Selection (DES) to choose or combine classifiers
          according to their estimated local competence.
        </p>

        <h3>Step-by-step workflow</h3>
        <ol>
          <li>
            <strong>Image input and preprocessing:</strong> the image is prepared
            using the preprocessing steps implemented for this method. Dataset
            preparation also included resizing and normalization; the exact
            inference preprocessing must match the training pipeline.
          </li>
          <li>
            <strong>Disease-related feature extraction:</strong> extract numerical
            characteristics from the image. The recorded feature set includes
            intensity statistics, Gray-Level Co-occurrence Matrix (GLCM) texture
            features, and contour-based features.
          </li>
          <li>
            <strong>Feature selection:</strong> the recorded disease-feature
            dataset contained 22 features, with 15 selected features used in
            the reduced-feature experiment.
          </li>
          <li>
            <strong>Feature scaling:</strong> apply the fitted StandardScaler.
            It must be fitted on training data only and reused for validation,
            test, and inference data.
          </li>
          <li>
            <strong>Classical classifiers:</strong> evaluate the implemented
            classifier pool, which includes models such as Random Forest, SVM,
            Gradient Boosting, XGBoost, LightGBM, CatBoost, Extra Trees,
            Logistic Regression, MLP, and AdaBoost.
          </li>
          <li>
            <strong>Dynamic Ensemble Selection:</strong> Meta-DES estimates
            classifier competence using the designated DSEL region and uses
            that information to make a prediction for a new sample. It is
            different from simply averaging every model's prediction.
          </li>
          <li>
            <strong>Evaluation:</strong> review accuracy, precision, recall,
            F1-score, ROC-AUC, and the confusion matrix on the held-out test set.
          </li>
        </ol>

        <div className="equation-panel">
          <span>Recorded reduced-feature representation</span>
          <strong>22 extracted features → 15 selected features</strong>
          <span>Classical ML classifier pool + Dynamic Ensemble Selection</span>
          <strong>Final PCOS / Non-PCOS classification</strong>
        </div>

        <div className="flowchart-toolbar">
          <span>METHOD 1 WORKFLOW</span>
          <ExportFlowchartButton
            selector=".ultrasound-flowchart"
            filename="ultrasound-image-classification-flowchart.svg"
          />
        </div>
        <Flowchart
          definition={ultrasoundFlowchart}
          chartClass="ultrasound-flowchart"
        />
      </section>

      <section className="research-section">
        <h2>03. Method 2 — Quantum Feature-Based Classification</h2>
        <p>
          The second method investigates a hybrid quantum-classical workflow.
          Rather than using the reduced disease-related feature set, it
          transforms small image patches into quantum-circuit measurement
          features, then supplies the resulting feature vector to classical
          machine-learning models and Dynamic Ensemble Selection.
        </p>

        <h3>Step-by-step workflow</h3>
        <ol>
          <li>
            <strong>Preprocessing:</strong> the recorded quantum workflow
            converts the image to grayscale, resizes it to 224 × 224, applies
            CLAHE contrast enhancement, creates an adaptive-threshold
            representation, applies the configured transformations, and then
            resizes the enhanced image to 28 × 28 and normalizes it to 0–1.
            Training and inference must use compatible preprocessing.
          </li>
          <li>
            <strong>Patch extraction:</strong> divide each 28 × 28 image into
            49 non-overlapping patches, each measuring 4 × 4 pixels.
          </li>
          <li>
            <strong>Quantum encoding:</strong> each patch has 16 pixel values,
            which are encoded into a 16-qubit circuit using the configured
            rotation operations.
          </li>
          <li>
            <strong>Quantum feature measurements:</strong> the circuit applies
            its configured transformations and measures Pauli-Z expectation
            values, producing 16 values per patch.
          </li>
          <li>
            <strong>Feature assembly:</strong> concatenate the 49 patch-level
            vectors to create 784 quantum-derived features per image. The
            recorded feature matrix has shape (3968, 784).
          </li>
          <li>
            <strong>Classification and selection:</strong> use the compatible
            feature scaler, classical classifier pool, and the implemented
            dynamic selection method.
          </li>
          <li>
            <strong>Evaluation:</strong> assess the final predictions with
            classification metrics and a confusion matrix.
          </li>
        </ol>

        <div className="equation-panel">
          <span>16 pixel values encoded per patch</span>
          <strong>16 qubits → 16 measured features per patch</strong>
          <span>49 patches × 16 features</span>
          <strong>784 quantum-derived features per image</strong>
        </div>

        <div className="flowchart-toolbar">
          <span>METHOD 2 WORKFLOW</span>
          <ExportFlowchartButton
            selector=".quantum-flowchart"
            filename="quantum-feature-classification-flowchart.svg"
          />
        </div>
        <Flowchart
          definition={quantumFlowchart}
          chartClass="quantum-flowchart"
        />

        <p className="research-note">
          Quantum-derived features are an experimental representation in this
          project. Their use does not, by itself, demonstrate quantum advantage
          or superior classification performance.
        </p>
      </section>

      <section className="research-section">
        <h2>04. Dataset preparation</h2>
        <p>
          The recorded dataset preparation began with 11,799 image files.
          Perceptual hashing was used to identify likely duplicates, followed
          by structural similarity index (SSIM) verification. The final
          cleaned dataset contains 3,968 images.
        </p>

        <div className="research-table-wrap">
          <table className="research-table">
            <thead>
              <tr><th>Dataset detail</th><th>Count</th></tr>
            </thead>
            <tbody>
              <tr><td>Original image files checked</td><td>11,799</td></tr>
              <tr><td>Unique images after initial duplicate check</td><td>3,996</td></tr>
              <tr><td>Duplicate copies identified</td><td>7,803</td></tr>
              <tr><td>Final cleaned images after SSIM verification</td><td>3,968</td></tr>
              <tr><td>PCOS class</td><td>3,179</td></tr>
              <tr><td>Non-PCOS class</td><td>789</td></tr>
            </tbody>
          </table>
        </div>

        <p className="research-note">
          The recorded dataset is imbalanced, with more PCOS images than
          Non-PCOS images. Duplicate removal is not the same as class balancing;
          any balancing method should be documented separately if it was used.
          Patient-level independence should also be checked before publication.
        </p>
      </section>

      <section className="research-section">
        <h2>05. What is Dynamic Ensemble Selection?</h2>
        <p>
          Instead of assuming that one classifier will be best for every image,
          Dynamic Ensemble Selection uses a designated region of labelled
          validation data—the DSEL set—to estimate which classifiers are likely
          to perform well near the sample being classified. The selected
          classifier or classifiers then contribute to the final prediction,
          depending on the specific DES method.
        </p>
        <ul>
          <li><strong>KNORA-E:</strong> selects classifiers based on whether they correctly classify samples in the local region of competence.</li>
          <li><strong>KNORA-U:</strong> uses local correctness to determine which classifiers contribute to a prediction.</li>
          <li><strong>Meta-DES:</strong> uses meta-level competence estimation to assess candidate classifiers.</li>
        </ul>
        <p>
          The recorded experiments include KNORA-E, KNORA-U, and Meta-DES.
          The exact classifier pool, DSEL configuration, and fitting procedure
          should follow the final training code.
        </p>
      </section>

      <section className="research-section">
        <h2>06. Recorded performance comparison</h2>
        <p>
          The following figures are the recorded Meta-DES results for the two
          experiments. They should be interpreted as experimental results,
          not clinical diagnostic performance.
        </p>

        <div className="research-table-wrap">
          <table className="research-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Ultrasound Image-Based</th>
                <th>Quantum Feature-Based</th>
              </tr>
            </thead>
            <tbody>
              <tr><td>Accuracy</td><td>98.61%</td><td>96.47%</td></tr>
              <tr><td>PCOS precision</td><td>98.90%</td><td>97.35%</td></tr>
              <tr><td>PCOS recall</td><td>99.37%</td><td>98.27%</td></tr>
              <tr><td>PCOS F1-score</td><td>99.14%</td><td>97.81%</td></tr>
              <tr><td>ROC-AUC</td><td>99.17%</td><td>95.10%</td></tr>
            </tbody>
          </table>
        </div>

        <p className="research-note">
          Confirm that both experiments used comparable held-out data, class
          definitions, and evaluation protocols before making a direct
          performance claim. The quantum experiment's recorded confusion counts
          under the PCOS-positive convention are TP = 625, FN = 11, FP = 17,
          and TN = 141.
        </p>
      </section>

      <section className="research-section">
        <h2>07. Why Method 1 is the primary approach</h2>
        <p>
          Ultrasound Image-Based Classification is the current preferred
          approach for the application for the following research and
          engineering reasons:
        </p>
        <div className="architecture-grid">
          <article>
            <span>01</span>
            <h3>Stronger recorded metrics</h3>
            <p>
              The recorded experiment reports 98.61% accuracy and a 99.14%
              PCOS F1-score, higher than the recorded quantum experiment.
              This supports further investigation, provided the evaluation
              protocols are comparable.
            </p>
          </article>
          <article>
            <span>02</span>
            <h3>Direct image-feature analysis</h3>
            <p>
              Intensity, texture, and contour features provide a direct
              numerical representation of image characteristics that can be
              inspected and analysed.
            </p>
          </article>
          <article>
            <span>03</span>
            <h3>Simpler feature workflow</h3>
            <p>
              It avoids the extra quantum patch encoding and circuit simulation
              stages. Actual runtime and resource savings should still be
              measured rather than assumed.
            </p>
          </article>
          <article>
            <span>04</span>
            <h3>Quantum method remains valuable</h3>
            <p>
              The second method remains an important experimental comparison
              that helps investigate whether quantum-derived representations
              offer benefits over conventional feature engineering.
            </p>
          </article>
        </div>
        <p className="research-note">
          Method 1 is the preferred research direction based on the currently
          recorded experiments; this is not proof of clinical readiness or
          generalization to other populations.
        </p>
      </section>

      <section className="research-section">
        <h2>08. Evaluation and limitations</h2>
        <p>
          The recorded quantum experiment used 2,380 training samples, 794
          DSEL samples, and 794 held-out test samples. Keep the held-out test
          set separate from model fitting and model-selection decisions.
          Confirm the split protocol for Method 1 separately before presenting
          the two methods as a controlled comparison.
        </p>
        <ul>
          <li>This application is a research prototype, not a clinically validated diagnostic tool.</li>
          <li>High test metrics do not guarantee performance on data from other hospitals, devices, or populations.</li>
          <li>Duplicate removal does not guarantee patient-level independence across data partitions.</li>
          <li>The class imbalance should be considered when interpreting accuracy and class-specific metrics.</li>
          <li>Quantum-derived features should be compared against suitable classical baselines to assess their value.</li>
          <li>Training and inference preprocessing must match, and uploaded images should be handled securely.</li>
        </ul>
      </section>

      <section className="research-section">
        <h2>09. Future work</h2>
        <ul>
          <li>Verify and document the complete Method 1 preprocessing and inference path.</li>
          <li>Confirm comparable evaluation protocols and perform patient-level splitting where identifiers permit.</li>
          <li>Evaluate the models on an independent external dataset.</li>
          <li>Compare disease-related features and quantum-derived features under a controlled experimental setup.</li>
          <li>Report per-class metrics, confidence intervals, calibration, and error analysis.</li>
          <li>Improve explainability, privacy, and usability before any real-world evaluation.</li>
        </ul>
      </section>

      <footer className="research-footer">
        <strong>Aether Research</strong>
        <span>PCOS ultrasound classification · Research prototype</span>
      </footer>
    </main>
  );
}

export default AboutResearch;
