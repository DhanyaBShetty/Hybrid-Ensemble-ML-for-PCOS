
import { useState } from "react";
import "./App.css";
import "./ModelPerformanceCharts.css";
import "./Pipeline1.css";

import UltrasoundAnalysis from "./UltrasoundAnalysis";
import AboutResearch from "./AboutResearch";
import Pipeline1 from "./Pipeline1";

const navigation = [
  { label: "Overview", icon: "⌂" },
  { label: "Quantum Feature Analysis", icon: "◉" },
  { label: "Ultrasound Image Analysis", icon: "◈" },
  { label: "Model Performance", icon: "▥" },
  { label: "About Research", icon: "⌘" },
];

// Existing recorded metrics belong to Pipeline 2.
// Do not reuse these as Pipeline 1 results.
const overviewMetrics = [
  { label: "Accuracy", value: "98.61%", detail: "Ultrasound image-based Meta-DES" },
  { label: "PCOS Precision", value: "98.90%", detail: "Precision for the PCOS class" },
  { label: "PCOS Recall", value: "99.37%", detail: "Recall for the PCOS class" },
  { label: "PCOS F1-Score", value: "99.14%", detail: "Precision-recall balance" },
];

// Final held-out evaluation results supplied for the ultrasound image-based approach.
const ultrasoundMetrics = [
  { label: "Accuracy", value: 98.61, detail: "Overall correct predictions", icon: "◈" },
  { label: "PCOS precision", value: 98.90, detail: "Predicted PCOS cases that were correct", icon: "◎" },
  { label: "PCOS recall", value: 99.37, detail: "Actual PCOS cases correctly identified", icon: "↗" },
  { label: "PCOS F1-score", value: 99.14, detail: "Balance of precision and recall", icon: "◇" },
  { label: "ROC-AUC", value: 99.17, detail: "Recorded threshold-discrimination score", icon: "⌁" },
];

const ultrasoundMatrix = [
  { actual: "PCOS", pcos: 632, nonPcos: 4 },
  { actual: "Non-PCOS", pcos: 7, nonPcos: 151 },
];

const evaluationMetrics = [
  { label: "Accuracy", value: 96.47, detail: "Overall correct predictions", icon: "◈" },
  { label: "PCOS precision", value: 97.35, detail: "Predicted PCOS cases that were correct", icon: "◎" },
  { label: "PCOS recall", value: 98.27, detail: "Actual PCOS cases correctly identified", icon: "↗" },
  { label: "PCOS F1-score", value: 97.81, detail: "Balance of precision and recall", icon: "◇" },
  { label: "ROC-AUC", value: 95.10, detail: "Recorded threshold-discrimination score", icon: "⌁" },
];

const matrix = [
  { actual: "PCOS", pcos: 625, nonPcos: 11 },
  { actual: "Non-PCOS", pcos: 17, nonPcos: 141 },
];

// Saved Pipeline 2 results from the existing application.
const modelResults = [
  { model: "Meta-DES", accuracy: 96.47, precision: 97.35, recall: 98.27, f1: 97.81, auc: 95.10 },
  { model: "SVM", accuracy: 95.47, precision: 97.32, recall: 97.01, f1: 97.17, auc: 98.36 },
  { model: "KNORA-U", accuracy: 95.34, precision: 96.01, recall: 98.27, f1: 97.13, auc: 97.94 },
  { model: "Random Forest", accuracy: 95.21, precision: 95.58, recall: 98.58, f1: 97.06, auc: 97.08 },
  { model: "LightGBM", accuracy: 95.21, precision: 96.00, recall: 98.11, f1: 97.05, auc: 98.05 },
  { model: "KNORA-E", accuracy: 95.21, precision: 96.43, recall: 97.64, f1: 97.03, auc: 95.76 },
  { model: "XGBoost", accuracy: 95.09, precision: 95.99, recall: 97.96, f1: 96.96, auc: 98.34 },
  { model: "Extra Trees", accuracy: 94.84, precision: 95.14, recall: 98.58, f1: 96.83, auc: 96.85 },
  { model: "CatBoost", accuracy: 94.71, precision: 95.27, recall: 98.27, f1: 96.75, auc: 98.06 },
  { model: "Logistic Regression", accuracy: 94.46, precision: 96.39, recall: 96.70, f1: 96.55, auc: 96.85 },
  { model: "MLP", accuracy: 94.33, precision: 96.24, recall: 96.70, f1: 96.47, auc: 98.24 },
  { model: "Gradient Boosting", accuracy: 93.83, precision: 94.67, recall: 97.80, f1: 96.21, auc: 97.33 },
  { model: "AdaBoost", accuracy: 89.55, precision: 89.44, recall: 98.58, f1: 93.79, auc: 95.91 },
];

function AccuracyChart() {
  return (
    <section className="panel model-chart-panel">
      <div className="panel-heading">
        <div>
          <h2>Accuracy comparison</h2>
          <p>All 13 models · held-out test set</p>
        </div>
        <span className="panel-badge">794 images</span>
      </div>

      <div className="model-bar-chart" role="img" aria-label="Accuracy comparison of all 13 quantum feature-based models">
        {modelResults.map((item) => (
          <div
            className={`model-bar-row ${item.model === "Meta-DES" ? "model-bar-highlight" : ""}`}
            key={item.model}
          >
            <span className="model-bar-label">{item.model}</span>
            <div className="model-bar-track">
              <div className="model-bar-fill" style={{ width: `${item.accuracy}%` }} />
            </div>
            <strong className="model-bar-value">{item.accuracy.toFixed(2)}%</strong>
          </div>
        ))}
      </div>

      <p className="chart-footnote">
        Quantum feature-based saved results. Meta-DES has the highest recorded accuracy in this table.
      </p>
    </section>
  );
}

function MetricComparisonChart() {
  const metrics = [
    { key: "precision", label: "Precision", color: "#a99ae8" },
    { key: "recall", label: "Recall", color: "#8d7bd5" },
    { key: "f1", label: "F1-score", color: "#6d5bc0" },
  ];

  return (
    <section className="panel model-chart-panel">
      <div className="panel-heading">
        <div>
          <h2>PCOS classification metrics</h2>
          <p>Quantum feature-based: precision, recall and F1-score</p>
        </div>
      </div>

      <div className="metric-chart-legend">
        {metrics.map((metric) => (
          <span key={metric.key}>
            <i style={{ background: metric.color }} />
            {metric.label}
          </span>
        ))}
      </div>

      <div className="model-bar-chart grouped-metric-chart" role="img" aria-label="Pipeline 2 precision, recall and F1-score comparison">
        {modelResults.map((item) => (
          <div
            className={`model-bar-row ${item.model === "Meta-DES" ? "model-bar-highlight" : ""}`}
            key={item.model}
          >
            <span className="model-bar-label">{item.model}</span>
            <div className="grouped-bars">
              {metrics.map((metric) => (
                <div className="grouped-bar-track" key={metric.key}>
                  <div
                    className="grouped-bar-fill"
                    style={{ width: `${item[metric.key]}%`, background: metric.color }}
                  />
                </div>
              ))}
            </div>
            <strong className="model-bar-value">{item.f1.toFixed(2)}%</strong>
          </div>
        ))}
      </div>

      <p className="chart-footnote">
        The value at right is the PCOS F1-score; all bars use a 0–100% scale.
      </p>
    </section>
  );
}

function RocAucChart() {
  return (
    <section className="panel model-chart-panel">
      <div className="panel-heading">
        <div>
          <h2>ROC-AUC comparison</h2>
          <p>Quantum feature-based recorded ROC-AUC scores</p>
        </div>
      </div>

      <div className="model-bar-chart" role="img" aria-label="Pipeline 2 ROC-AUC comparison">
        {modelResults
          .slice()
          .sort((a, b) => b.auc - a.auc)
          .map((item) => (
            <div
              className={`model-bar-row ${item.model === "Meta-DES" ? "model-bar-highlight" : ""}`}
              key={item.model}
            >
              <span className="model-bar-label">{item.model}</span>
              <div className="model-bar-track">
                <div className="model-bar-fill auc-bar-fill" style={{ width: `${item.auc}%` }} />
              </div>
              <strong className="model-bar-value">{item.auc.toFixed(2)}%</strong>
            </div>
          ))}
      </div>

      <p className="chart-footnote">
        SVM has the highest recorded ROC-AUC (98.36%), which differs from the accuracy ranking.
      </p>
    </section>
  );
}

const pipeline = [
  { number: "01", title: "Dataset preparation", description: "Image cleaning, duplicate detection and preprocessing." },
  { number: "02", title: "Quantum feature extraction", description: "16-qubit circuit-based extraction from 49 image patches." },
  { number: "03", title: "Classical model training", description: "Training and evaluation of multiple machine learning classifiers." },
  { number: "04", title: "Dynamic ensemble selection", description: "Meta-DES-based selection and classification." },
];

function MetricCards({ metrics, detailed = false }) {
  return (
    <section className={`metrics-grid ${detailed ? "performance-metrics-grid" : ""}`}>
      {metrics.map((metric, index) => (
        <article className="metric-card" key={metric.label}>
          <div className={`metric-icon metric-icon-${(index % 4) + 1}`}>
            {metric.icon || ["◈", "◎", "↗", "◇"][index % 4]}
          </div>
          <p className="metric-label">{metric.label}</p>
          <h3>{typeof metric.value === "number" ? `${metric.value.toFixed(2)}%` : metric.value}</h3>
          <p className="metric-detail">{metric.detail}</p>
          {detailed && (
            <div className="metric-progress-track">
              <div className="metric-progress-fill" style={{ width: `${metric.value}%` }} />
            </div>
          )}
        </article>
      ))}
    </section>
  );
}

function ConfusionMatrix({ detailed = false, approach = "quantum" }) {
  const displayedMatrix = approach === "ultrasound" ? ultrasoundMatrix : matrix;
  const approachTitle = approach === "ultrasound" ? "Ultrasound Image–Based Classification" : "Quantum Feature–Based Classification";
  return (
    <section className="panel confusion-panel">
      <div className="panel-heading">
        <div>
          <h2>Confusion Matrix</h2>
          <p>{approachTitle} · Meta-DES · recorded evaluation</p>
        </div>
        <span className="panel-badge">794 images</span>
      </div>

      <div className="matrix-wrap">
        <p className="matrix-axis-label">Predicted class →</p>
        <div className="matrix-column-labels">
          <span>PCOS</span>
          <span>Non-PCOS</span>
        </div>
        <div className="matrix-content">
          <div className="matrix-row-labels">
            <span>PCOS</span>
            <span>Non-PCOS</span>
          </div>
          <div className="matrix-cells">
            {displayedMatrix.map((row) => (
              <div className="matrix-row" key={row.actual}>
                <div className={`matrix-cell ${row.actual === "PCOS" ? "matrix-correct" : "matrix-error"}`}>
                  <strong>{row.pcos}</strong>
                  {detailed && <small>{row.actual === "PCOS" ? "True positive" : "False positive"}</small>}
                </div>
                <div className={`matrix-cell ${row.actual === "PCOS" ? "matrix-error" : "matrix-correct"}`}>
                  <strong>{row.nonPcos}</strong>
                  {detailed && <small>{row.actual === "PCOS" ? "False negative" : "True negative"}</small>}
                </div>
              </div>
            ))}
          </div>
        </div>
        <p className="matrix-footnote">
          Rows show actual classes; columns show predicted classes. PCOS is treated as the positive class.
        </p>
      </div>

      <div className="matrix-legend">
        <span><i className="legend-dot legend-correct" /> Correct classifications</span>
        <span><i className="legend-dot legend-error" /> Incorrect classifications</span>
      </div>
    </section>
  );
}

function Overview({ onNavigate }) {
  return (
    <>
      <section className="hero">
        <div className="hero-content">
          <span className="hero-tag">RESEARCH PROJECT</span>
          <h1>PCOS Classification<br /><span>Comparative Research</span></h1>
          <p>
            We evaluated disease-feature extraction and quantum feature-based approaches for PCOS classification from ultrasound images.
          </p>
          <button className="primary-button" onClick={() => onNavigate("Ultrasound Image Analysis")}>
            Start Image Analysis <span>→</span>
          </button>
        </div>
        <div className="hero-decoration" aria-hidden="true">
          <div className="orb orb-one" />
          <div className="orb orb-two" />
          <div className="orb orb-three" />
          <div className="orb-center">Q</div>
          <span className="orbit-label">QUANTUM + ML</span>
        </div>
      </section>

      <section className="section-heading">
        <div>
          <h2>Model Overview</h2>
          <p>Selected approach: ultrasound image-based classification with dynamic ensemble selection</p>
        </div>
        <button className="text-button" onClick={() => onNavigate("Model Performance")}>
          View detailed results →
        </button>
      </section>

      <MetricCards metrics={overviewMetrics} />

      <div className="dashboard-grid">
        <ConfusionMatrix approach="ultrasound" />
        <section className="panel dataset-panel">
          <div className="panel-heading">
            <div>
              <h2>Dataset Summary</h2>
              <p>Cleaned ultrasound image dataset</p>
            </div>
            <span className="dataset-icon">▧</span>
          </div>
          <div className="dataset-total"><strong>3,968</strong><span>images</span></div>
          <div className="dataset-bar">
            <div className="dataset-pcos" />
            <div className="dataset-nonpcos" />
          </div>
          <div className="dataset-legend">
            <div><span className="legend-dot legend-pcos" /><span>PCOS</span><strong>3,179</strong><small>80.1%</small></div>
            <div><span className="legend-dot legend-nonpcos" /><span>Non-PCOS</span><strong>789</strong><small>19.9%</small></div>
          </div>
          <button className="secondary-button" onClick={() => onNavigate("About Research")}>
            Explore the methodology →
          </button>
        </section>
      </div>

      <section className="panel interpretation-panel">
        <div className="panel-heading"><div>
          <h2>Comparative Evaluation & Final Selection</h2>
          <p>Why the ultrasound image-based approach was selected</p>
        </div></div>
        <div className="interpretation-grid">
          <article><span className="interpretation-number">01</span><div><h3>Ultrasound Image–Based Classification</h3><p>Uses preprocessing, selected disease-related features and dynamic ensemble selection. Recorded Meta-DES results: 98.61% accuracy, 99.14% PCOS F1-score and 99.17% ROC-AUC.</p></div></article>
          <article><span className="interpretation-number">02</span><div><h3>Quantum Feature–Based Classification</h3><p>Uses quantum-derived image features with classical machine-learning classifiers and dynamic ensemble selection. Recorded Meta-DES results: 96.47% accuracy, 97.81% PCOS F1-score and 95.10% ROC-AUC.</p></div></article>
          <article><span className="interpretation-number">03</span><div><h3>Final decision</h3><p>Based on the supplied recorded Meta-DES metrics, the ultrasound image-based approach scored higher on accuracy, precision, recall, F1-score and ROC-AUC, so it was selected for the final project workflow.</p></div></article>
        </div>
      </section>

      <section className="panel pipeline-panel">
        <div className="panel-heading">
          <div>
            <h2>Quantum Feature Workflow</h2>
            <p>One of the two approaches evaluated during the research</p>
          </div>
          <button className="text-button" onClick={() => onNavigate("About Research")}>
            Full workflow →
          </button>
        </div>
        <div className="pipeline-grid">
          {pipeline.map((step) => (
            <article className="pipeline-step" key={step.number}>
              <span className="pipeline-number">{step.number}</span>
              <h3>{step.title}</h3>
              <p>{step.description}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="panel pipeline-panel">
        <div className="panel-heading">
          <div>
            <h2>Explore Both Approaches</h2>
            <p>Two evaluated methods within the same research project</p>
          </div>
        </div>
        <div className="pipeline-grid">
          <article className="pipeline-step">
            <span className="pipeline-number">01</span>
            <h3>Ultrasound Image–Based Classification</h3>
            <p>Image preprocessing, 15 selected disease features and dynamic ensemble models.</p>
            <button className="secondary-button" onClick={() => onNavigate("Ultrasound Image Analysis")}>
              Open Ultrasound Image Analysis →
            </button>
          </article>
          <article className="pipeline-step">
            <span className="pipeline-number">02</span>
            <h3>Quantum Feature–Based Classification</h3>
            <p>Quantum feature extraction and classical machine learning evaluation.</p>
            <button className="secondary-button" onClick={() => onNavigate("Quantum Feature Analysis")}>
              Open Quantum Feature Analysis →
            </button>
          </article>
        </div>
      </section>

      <p className="disclaimer">
        Research prototype only. Displayed metrics are saved experimental results,
        not clinical validation or live predictions.
      </p>
    </>
  );
}

function ModelPerformance({ onNavigate }) {
  return (
    <>
      <section className="page-intro">
        <span className="hero-tag">EVALUATION RESULTS</span>
        <h1>Model Performance</h1>
        <p>
          Recorded results for both evaluated approaches are compared below. The detailed 13-model charts that follow describe the quantum feature-based evaluation. These are saved experimental results, not live predictions or clinical validation.
        </p>
      </section>

      <section className="performance-summary">
        <div>
          <span className="summary-eyebrow">SELECTED APPROACH</span>
          <h2>Ultrasound Image–Based Classification</h2>
          <p>Recorded Meta-DES accuracy of 98.61% and PCOS F1-score of 99.14%, higher than the quantum feature-based results shown here.</p>
        </div>
        <div className="summary-stat"><strong>794</strong><span>held-out test images</span></div>
      </section>

      <section className="panel interpretation-panel">
        <div className="panel-heading"><div><h2>Meta-DES: Approach Comparison</h2><p>Recorded evaluation metrics, shown as percentages</p></div></div>
        <div className="dashboard-grid">
          <div className="class-results-panel">
            <h3>Ultrasound Image–Based Classification</h3>
            <MetricCards metrics={ultrasoundMetrics} detailed />
          </div>
          <div className="class-results-panel">
            <h3>Quantum Feature–Based Classification</h3>
            <MetricCards metrics={evaluationMetrics} detailed />
          </div>
        </div>
        <p className="chart-footnote">The ultrasound image-based approach has higher recorded Meta-DES values across these five metrics. Confirm identical test split and evaluation conditions before making a formal scientific head-to-head claim.</p>
      </section>
      <ConfusionMatrix approach="ultrasound" detailed />
      <h2>Quantum Feature–Based Model Results</h2>
      <AccuracyChart />
      <MetricComparisonChart />
      <RocAucChart />

      <div className="dashboard-grid performance-main-grid">
        <ConfusionMatrix detailed approach="quantum" />
        <section className="panel class-results-panel">
          <div className="panel-heading">
            <div>
              <h2>Meta-DES classification counts</h2>
              <p>Quantum feature-based recorded confusion-matrix values</p>
            </div>
          </div>

          <div className="class-result-row">
            <div className="class-result-heading">
              <span className="class-swatch pcos-swatch" />
              <strong>Actual PCOS</strong>
              <span>636 images</span>
            </div>
            <div className="count-track">
              <div className="count-fill pcos-fill" style={{ width: `${625 / 636 * 100}%` }} />
            </div>
            <p><strong>625</strong> correctly classified · <strong>11</strong> classified as Non-PCOS</p>
          </div>

          <div className="class-result-row">
            <div className="class-result-heading">
              <span className="class-swatch nonpcos-swatch" />
              <strong>Actual Non-PCOS</strong>
              <span>158 images</span>
            </div>
            <div className="count-track">
              <div className="count-fill nonpcos-fill" style={{ width: `${141 / 158 * 100}%` }} />
            </div>
            <p><strong>141</strong> correctly classified · <strong>17</strong> classified as PCOS</p>
          </div>
        </section>
      </div>

      <section className="panel interpretation-panel">
        <div className="panel-heading">
          <div>
            <h2>How to interpret these metrics</h2>
            <p>Definitions for the PCOS-positive evaluation convention</p>
          </div>
        </div>
        <div className="interpretation-grid">
          <article><span className="interpretation-number">01</span><div><h3>Accuracy</h3><p>Proportion of all test images classified correctly.</p></div></article>
          <article><span className="interpretation-number">02</span><div><h3>Precision</h3><p>Among images predicted as PCOS, the proportion labelled PCOS.</p></div></article>
          <article><span className="interpretation-number">03</span><div><h3>Recall</h3><p>Among actual PCOS images, the proportion classified as PCOS.</p></div></article>
          <article><span className="interpretation-number">04</span><div><h3>F1-score</h3><p>Harmonic mean of precision and recall.</p></div></article>
          <article><span className="interpretation-number">05</span><div><h3>ROC-AUC</h3><p>Measures class discrimination across thresholds when suitable prediction scores are available.</p></div></article>
        </div>
        <p className="disclaimer">
          These saved results do not establish clinical diagnostic performance or
          generalization to other populations. Verify metric calculations, label
          encoding, patient-level split integrity and the ROC-AUC source before publication.
        </p>
      </section>

      <button className="primary-button" onClick={() => onNavigate("About Research")}>
        Read the complete methodology →
      </button>
    </>
  );
}

export default function App() {
  const [activePage, setActivePage] = useState("Overview");

  function navigateTo(page) {
    setActivePage(page);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button
          className="brand"
          onClick={() => navigateTo("Overview")}
          aria-label="Go to overview"
        >
          <span className="brand-mark">E</span>
          <span className="brand-text">
            <strong>EPCOS</strong>
            <span>AI HEALTHCARE</span>
          </span>
        </button>

        <div className="sidebar-label">WORKSPACE</div>

        <nav className="sidebar-nav" aria-label="Main navigation">
          {navigation.map((item) => (
            <button
              key={item.label}
              className={`nav-item ${activePage === item.label ? "active" : ""}`}
              onClick={() => navigateTo(item.label)}
              aria-current={activePage === item.label ? "page" : undefined}
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.label}</span>
              {activePage === item.label && <span className="nav-active-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-research-card">
            <span className="research-card-icon">✳</span>
            <strong>Research workspace</strong>
            <p>Ultrasound features. Quantum comparison.</p>
            <button onClick={() => navigateTo("About Research")}>
              Explore project →
            </button>
          </div>
          <div className="sidebar-footer">
            <span className="status-dot" />
            <span>Research prototype</span>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>EPCOS Research</span>
            <span className="breadcrumb-separator">/</span>
            <strong>{activePage}</strong>
          </div>
          <div className="topbar-right">
            <span className="topbar-status"><span className="status-dot" />Experimental</span>
            <div className="profile-avatar">AR</div>
          </div>
        </header>

        <div className="page-content">
          {activePage === "Overview" && <Overview onNavigate={navigateTo} />}

          {activePage === "Quantum Feature Analysis" && <UltrasoundAnalysis />}

          {activePage === "Ultrasound Image Analysis" && <Pipeline1 />}

          {activePage === "About Research" && <AboutResearch />}

          {activePage === "Model Performance" && <ModelPerformance onNavigate={navigateTo} />}
        </div>
      </main>
    </div>
  );
}
