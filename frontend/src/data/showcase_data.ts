/**
 * Verified data constants for the ExoSight Portfolio Showcase (/showcase).
 *
 * Every scientific metric below is sourced verbatim from frozen repository reports:
 * - V1 Pilot: ml/evaluation/evaluation_report.json (also bundled in project_artifacts.json)
 * - Track B v2: data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json
 * - V3 Independent Holdout: data/processed_v3/evaluation/v3_evaluation_metrics.json
 *
 * IMPORTANT: Cohorts are strictly separate and MUST NOT be merged or compared directly.
 */

export const PROJECT_LINKS = {
  website: "https://exo-sight-mu.vercel.app",
  api: "https://exosight-api.onrender.com",
  github: "https://github.com/jashandeepgill2212/ExoSight",
  release:
    "https://github.com/jashandeepgill2212/ExoSight/releases/tag/v1.0.0",
  securityPolicy:
    "https://github.com/jashandeepgill2212/ExoSight/security/policy",
  presentationPdf: "/showcase/exosight_presentation.pdf",
  // Set only after uploading the editable PPTX as a verified GitHub Release asset.
  presentationPptxUrl:
    "https://github.com/jashandeepgill2212/ExoSight/releases/download/v1.0.0/exosight_project_presentation.pptx",
} as const;

export interface ExplainerVideoItem {
  id: "landscape" | "vertical";
  title: string;
  formatLabel: string;
  resolution: string;
  duration: string;
  aspectClass: string;
  posterSrc: string;
  posterAlt: string;
  summary: string;
  /** Populate ONLY with a verified public/unlisted YouTube URL. Null renders an honest pending badge. */
  youtubeUrl: string | null;
  localArchivePath: string;
  sizeNote: string;
}

export const EXPLAINER_VIDEOS: ExplainerVideoItem[] = [
  {
    id: "landscape",
    title: "ExoSight Explainer — Widescreen Edition",
    formatLabel: "16:9 Landscape",
    resolution: "1920 × 1080 · 30 fps",
    duration: "2:10",
    aspectClass: "aspect-video",
    posterSrc: "/showcase/poster-video-16-9.png",
    posterAlt:
      "ExoSight landscape explainer video poster showing the ExoSight title lockup over the deep-space exoplanet hero",
    summary:
      "Full 8-scene overview covering transit photometry, NASA Kepler DR25 data, ExoplanetCNN1D, architecture, live API screening, and limitations.",
    youtubeUrl: "https://youtu.be/q33hVrBUTgo",
    localArchivePath: "docs/video-production/exosight_video_16_9.mp4",
    sizeNote: "18.0 MB local master (not committed to frontend bundle)",
  },
  {
    id: "vertical",
    title: "ExoSight Explainer — Mobile / Shorts Edition",
    formatLabel: "YouTube Shorts / 9:16",
    resolution: "1080 × 1920 · 30 fps",
    duration: "2:10",
    aspectClass: "aspect-[9/16]",
    posterSrc: "/showcase/poster-video-9-16.png",
    posterAlt:
      "ExoSight vertical explainer video poster showing the transit photometry animation and light-curve dip",
    summary:
      "Independently composed vertical edition built for mobile viewing with enlarged charts, stacked CNN layers, and safe-area captions.",
    youtubeUrl: "https://youtube.com/shorts/p00amAFs6Rc",
    localArchivePath: "docs/video-production/exosight_video_9_16.mp4",
    sizeNote: "15.8 MB local master (not committed to frontend bundle)",
  },
];

export const STACK_PRODUCTION = [
  {
    group: "Frontend Application",
    items:
      "Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS, Recharts, Three.js (GLSL shaders), Lucide React",
  },
  {
    group: "Backend & CPU Inference",
    items:
      "FastAPI, Uvicorn, Starlette, Pydantic, PyTorch ExoplanetCNN1D (43,681 params, input (2, 101))",
  },
  {
    group: "Locked Runtime Profile",
    items:
      "requirements-deploy.lock.txt (28 PyPI-pinned non-Torch pkgs) + torch==2.16.0+cpu (--no-deps)",
  },
  {
    group: "Hosting & Automation",
    items:
      "Vercel Hobby (frontend), Render Free CPU (backend, 1 worker), GitHub Actions CI, CodeQL",
  },
] as const;

export const STACK_RESEARCH = [
  {
    group: "Astronomy & Signal Processing",
    items: "Python 3.11, Lightkurve, Astropy, NumPy, Pandas, SciPy",
  },
  {
    group: "Training & Evaluation",
    items: "PyTorch, Scikit-learn, Matplotlib",
  },
  {
    group: "Testing & Verification",
    items: "pytest, httpx, ESLint, TypeScript compiler, Node.js 22 unit tests",
  },
  {
    group: "Local-Only Data Archives",
    items:
      "Raw Kepler DR25 FITS, lossless NPZ archives (~445 MB), and local V3 raw/processed directories (gitignored)",
  },
] as const;

export interface MetricRow {
  label: string;
  value: string;
  detail?: string;
}

export interface CohortResult {
  id: "v1" | "trackb" | "v3";
  badge: string;
  title: string;
  accentClass: string;
  borderClass: string;
  sampleSummary: string;
  caveat: string;
  sourcePath: string;
  metrics: MetricRow[];
}

export const SEPARATE_COHORTS: CohortResult[] = [
  {
    id: "v1",
    badge: "V1 Pilot · Deployed Checkpoint",
    title: "V1 Held-Out Test Set",
    accentClass: "text-cosmos-cyan",
    borderClass: "border-cosmos-cyan/35",
    sampleSummary:
      "99 usable unique stars (69 train / 15 val / 15 test). 353 correlated test windows (175 CONFIRMED, 178 FALSE POSITIVE). Best epoch 56, fixed threshold 0.50.",
    caveat:
      "Target-level mean probability across n = 15 independent stars. Wide 95% cluster-bootstrap CIs (Accuracy [46.67%, 93.33%], ROC-AUC [41.07%, 100.00%]).",
    sourcePath: "ml/evaluation/evaluation_report.json",
    metrics: [
      { label: "Target Mean Accuracy", value: "73.33%", detail: "n = 15 stars" },
      { label: "F1 Score", value: "75.00%", detail: "TN=5 FP=3 FN=1 TP=6" },
      { label: "ROC-AUC", value: "73.21%", detail: "0.7321" },
      { label: "PR-AUC", value: "63.21%", detail: "0.6321" },
    ],
  },
  {
    id: "trackb",
    badge: "Track B v2 · 5-Seed Benchmark",
    title: "Track B (default_policyB CNN)",
    accentClass: "text-cosmos-violet",
    borderClass: "border-cosmos-violet/35",
    sampleSummary:
      "299 usable target-uniform stars (209 train / 45 val / 45 test; excludes Track A stars). Five training seeds (42, 123, 2024, 3407, 7777).",
    caveat:
      "Values are 5-seed mean ± SD (ddof=1). SD represents training-seed variance ONLY — not finite-sample CIs, and NOT directly comparable to V1 or V3.",
    sourcePath:
      "data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json",
    metrics: [
      { label: "Accuracy (5-seed)", value: "84.00 ± 3.98%", detail: "n = 45 test stars" },
      { label: "F1 Score (5-seed)", value: "84.98 ± 2.91%", detail: "target mean" },
      { label: "ROC-AUC (5-seed)", value: "91.30 ± 1.22%", detail: "0.9130 ± 0.0122" },
      { label: "PR-AUC (5-seed)", value: "91.04 ± 1.38%", detail: "0.9104 ± 0.0138" },
    ],
  },
  {
    id: "v3",
    badge: "V3 Holdout · Frozen V1 CNN",
    title: "V3 Independent Holdout",
    accentClass: "text-cosmos-amber",
    borderClass: "border-cosmos-amber/35",
    sampleSummary:
      "50 independent stars (25 CONFIRMED, 25 FALSE POSITIVE cumulative KOI labels). 1,155 correlated windows (588 C, 567 FP). Zero V3 training or tuning.",
    caveat:
      "18 / 50 targets misclassified (TN=10, FP=15, FN=3, TP=22). Label provenance: unverified_cumulative_vs_dr25. Windows are correlated, not 1,155 independent stars.",
    sourcePath: "data/processed_v3/evaluation/v3_evaluation_metrics.json",
    metrics: [
      { label: "Target Mean Accuracy", value: "64.00%", detail: "n = 50 stars" },
      { label: "F1 Score", value: "70.97%", detail: "0.7097" },
      { label: "ROC-AUC", value: "66.24%", detail: "0.6624" },
      { label: "PR-AUC / Brier", value: "68.02%", detail: "Brier 0.2517" },
    ],
  },
];

export interface GalleryItem {
  id: string;
  src: string;
  alt: string;
  title: string;
  caption: string;
  category: "Live Application" | "Kepler Light Curves" | "Model Evaluation";
  aspect: "landscape" | "chart";
}

export const GALLERY_ITEMS: GalleryItem[] = [
  {
    id: "homepage",
    src: "/showcase/exosight-homepage.png",
    alt: "ExoSight live homepage featuring a procedural 3D exoplanet hero and live CPU inference API telemetry",
    title: "Live Homepage ( / )",
    caption:
      "Procedural 3D WebGL exoplanet hero paired with live telemetry from GET /health and GET /model/info.",
    category: "Live Application",
    aspect: "landscape",
  },
  {
    id: "predict",
    src: "/showcase/exosight-prediction.png",
    alt: "ExoSight prediction console showing CSV upload, manual entry tabs, schema guide, and live screening panel",
    title: "Prediction Console ( /predict )",
    caption:
      "Validated (2 × 101) CSV upload and manual entry console with raw FITS rejection and zero placeholder scores.",
    category: "Live Application",
    aspect: "landscape",
  },
  {
    id: "performance",
    src: "/showcase/exosight-performance.png",
    alt: "ExoSight performance dashboard displaying frozen V1 pilot metrics, baselines, and sample-size limitation note",
    title: "Performance Dashboard ( /performance )",
    caption:
      "Frozen V1 evaluation dashboard reporting n = 15 independent test stars, baseline comparisons, and 95% CIs.",
    category: "Live Application",
    aspect: "landscape",
  },
  {
    id: "methodology",
    src: "/showcase/exosight-methodology.png",
    alt: "ExoSight methodology page explaining Kepler DR25 cleaning, transit-window extraction, and CNN architecture",
    title: "Methodology Page ( /methodology )",
    caption:
      "End-to-end data acquisition, asymmetric MAD cleaning, BKJD window extraction, and leakage-check verification.",
    category: "Live Application",
    aspect: "landscape",
  },
  {
    id: "raw-vs-cleaned",
    src: "/charts/preprocessing/raw_vs_cleaned_lightcurve.png",
    alt: "Kepler DR25 raw versus cleaned PDCSAP light curve plot showing removed outlier spikes",
    title: "Raw vs. Cleaned Kepler Light Curve",
    caption:
      "Authentic STScI/MAST Kepler DR25 flux time series before and after quality masking and outlier handling.",
    category: "Kepler Light Curves",
    aspect: "chart",
  },
  {
    id: "raw-vs-norm",
    src: "/charts/preprocessing/raw_vs_normalized_flux.png",
    alt: "Transit-centered local out-of-transit normalized Kepler flux window",
    title: "Local Out-of-Transit Normalization",
    caption:
      "Transit-centered window normalizing baseline flux to zero so dip morphology can be screened consistently.",
    category: "Kepler Light Curves",
    aspect: "chart",
  },
  {
    id: "confirmed-windows",
    src: "/charts/preprocessing/example_confirmed_windows.png",
    alt: "Grid of six authentic preprocessed confirmed Kepler transit-centered light-curve windows",
    title: "Confirmed Transit Windows (Examples)",
    caption:
      "Six authentic preprocessed windows carrying cumulative archival CONFIRMED KOI labels.",
    category: "Kepler Light Curves",
    aspect: "chart",
  },
  {
    id: "false-positive-windows",
    src: "/charts/preprocessing/example_false_positive_windows.png",
    alt: "Grid of six authentic preprocessed false-positive Kepler light-curve windows",
    title: "False-Positive Windows (Examples)",
    caption:
      "Six authentic non-planetary signals illustrating why dips alone cannot confirm an exoplanet.",
    category: "Kepler Light Curves",
    aspect: "chart",
  },
  {
    id: "roc-curve",
    src: "/charts/model_training/roc_curve.png",
    alt: "ROC curve comparing ExoplanetCNN1D against Logistic Regression on V1 held-out test set",
    title: "V1 Evaluation ROC Curve",
    caption:
      "Window- and target-level ROC comparison against the classical Logistic Regression baseline (n = 15 stars).",
    category: "Model Evaluation",
    aspect: "chart",
  },
];
