# ExoSight

**ExoSight** is an automated exoplanet transit-screening and scientific analytics platform built around authentic **NASA Kepler DR25** light-curve observations and a lightweight PyTorch 1D Convolutional Neural Network (`ExoplanetCNN1D`). It combines reproducible machine-learning evaluation pipelines, a hardened **FastAPI** CPU inference service, and a 14-route **Next.js 15** interactive web dashboard.

> **Scientific Screening Disclaimer:** Every score produced by ExoSight is an automated screening output from experimental models trained on limited subsets of NASA Kepler observations. Predictions do **not** constitute scientific confirmation or disproof of an exoplanet and do not rule out astrophysical false positives. Throughout the datasets, API, UI, and reports, archival **`CONFIRMED`**, **`CANDIDATE`**, and **`FALSE POSITIVE`** KOI labels are strictly separated.

---

## Live Links

- **Live Web Application:** https://exo-sight-mu.vercel.app
- **Production Backend API:** https://exosight-api.onrender.com
- **GitHub Repository:** https://github.com/jashandeepgill2212/ExoSight

*(The backend runs on Render Free and sleeps after periods of inactivity; the first request after spin-down may take roughly 30 seconds to wake up.)*

---

## Preview

![ExoSight homepage showing the procedural 3D exoplanet visualization and live ExoplanetCNN1D telemetry from the CPU inference API](docs/screenshots/exosight-homepage.png)
*ExoSight live homepage (`/`): procedural 3D exoplanet visualization and live telemetry from the frozen `ExoplanetCNN1D` CPU API (V1 pilot cohort, n = 15 independent test stars).*

![ExoSight prediction console showing CSV upload, manual entry, accepted schemas, and awaiting-input screening panel](docs/screenshots/exosight-prediction.png)
*ExoSight prediction workflow (`/predict`): preprocessed `(2 × 101)` CSV upload and manual entry console with raw FITS rejection, accepted schema guidance, and live screening result panel (placeholder predictions are never displayed).*

---

## Table of Contents

- [Preview](#preview)
- [Key Capabilities](#key-capabilities)
- [Architecture & Hosting](#architecture--hosting)
- [Scientific Methodology & Provenance](#scientific-methodology--provenance)
- [Research Tracks & Verified Metrics](#research-tracks--verified-metrics)
- [Authentic V3 NASA Kepler Sample Library](#authentic-v3-nasa-kepler-sample-library)
- [Prediction Workflow](#prediction-workflow)
- [Security, Reliability & CI](#security-reliability--ci)
- [Local Development](#local-development)
- [Deployment Profile (Render Free & Vercel)](#deployment-profile-render-free--vercel)
- [Testing & Verification Snapshot](#testing--verification-snapshot)
- [Scientific Limitations](#scientific-limitations)
- [Repository Scope](#repository-scope)
- [License & Data Attribution](#license--data-attribution)

---

## Key Capabilities

- **Dual-channel 1D CNN screening (`/predict` → `POST /predict`):** Classifies preprocessed `(2, 101)` transit-centered light-curve windows on CPU using frozen `ExoplanetCNN1D` (`43,681` parameters, fixed threshold `0.50`, `torch.inference_mode()`).
- **Authentic NASA Kepler Sample Library (`/predict`):** Ten downloadable, SHA-256-verified Kepler DR25 sample CSVs drawn from an independent 50-star holdout cohort (`5 CONFIRMED`, `5 FALSE POSITIVE`), including both correctly classified and misclassified examples.
- **Candidate Explorer (`/explorer`):** Read-only search, filter, and sort over all `9,564` frozen NASA KOI cumulative catalogue rows (`8,214` unique host stars) with Track A / Track B membership provenance.
- **Model Comparison Laboratory (`/models`):** Side-by-side read-only view of frozen Track A (`n=99`) and Track B (`n=299`) five-seed CNN vs. Logistic Regression evaluations, splits, and the channel-0-only ablation.
- **Data Quality Monitor (`/data-quality`):** Cached summary checks over Track A / Track B acquisition, cadence conservation, and split-leakage reports.
- **Explainable AI (`/explain`):** Pure native-PyTorch local attribution (`Integrated Gradients` using the midpoint rule with default `128` steps, `Input × Gradient`, and sliding-window `Occlusion`) across frozen checkpoints. Attribution reflects model sensitivity, not physical transit causality.
- **Prediction Uncertainty Engine (`/uncertainty`):** Homogeneous 5-seed ensembles (seeds `42, 123, 2024, 3407, 7777`; no MC Dropout) with exact SHA-256 window lookup for live seed-42 verification against frozen Track B test predictions.
- **Zero-dependency Scientific Reports (`/reports`):** Dynamically generated JSON and print-ready HTML/SVG reports (`Print → Save as PDF`) with inline SVG charts, scoped iframe embedding for the production frontend origin, and mandatory scientific disclosures.
- **Local-only Analysis Routes (`/transit-lab`, `/diagnostics`):** Full raw, cleaned, phase-folded, and transit-centered light-curve inspection plus 8 heuristic false-positive screening indicators when the local DR25 lossless NPZ archive (`~445 MB`) is present and `ENABLE_LIGHTCURVE_LAB=true`. On the free hosting profile, these routes return an honest HTTP `503` (`reason: "disabled_on_free_tier"`) with no fabricated data.

---

## Architecture & Hosting

```text
Browser  ──►  Next.js 15 Frontend (Vercel Hobby: https://exo-sight-mu.vercel.app)
                   │
                   │  HTTPS JSON (CORS allowlist, 45–50s remote timeouts,
                   │  1× automatic retry on transient HTTP 503)
                   ▼
              FastAPI Backend (Render Free CPU: https://exosight-api.onrender.com)
                   │
                   ├── SecurityHeadersMiddleware (headers, HSTS, scoped report CSP)
                   ├── ConcurrencyLimitMiddleware (max 1 concurrent expensive route)
                   ├── RequestBodyLimitMiddleware (2 MiB /predict; 128 KiB XAI/unc.)
                   ├── RateLimitMiddleware (60 / 20 / 10 per min per IP)
                   └── PyTorch ExoplanetCNN1D (CPU-only, weights_only=True)
                        └── Frozen V1 & Track B checkpoints + lean metadata artifacts
```

### Offline Research vs. Production Runtime

- **Offline scientific pipeline (`requirements.txt`):** Full local research environment including `lightkurve`, `astropy`, `scipy`, `scikit-learn`, `matplotlib`, and related tooling used to download Kepler DR25 FITS files, clean/extract windows, train models, and produce frozen evaluation reports.
- **Production deployment runtime (`requirements-deploy.lock.txt` + `torch==2.16.0+cpu`):** Locked, PyPI-only list of `28` non-Torch runtime and transitive packages plus CPU-only PyTorch installed separately with `--no-deps`. Heavy astronomy, plotting, CUDA/NVIDIA, notebook, and testing packages are excluded from production.

### Directory Layout

```text
EXOPLANET-DETECTION/
├── .github/workflows/ci.yml     # ExoSight CI (backend Ubuntu 24.04 + frontend Node 22)
├── backend/                     # FastAPI inference & read-only research API
│   ├── app/
│   │   ├── config.py            # Paths, feature flags, CORS, limits, disclaimers
│   │   ├── main.py              # Lifespan loader, middleware wiring, conditional stubs
│   │   ├── middleware.py        # Security headers, HSTS, CSP, body/rate/concurrency gates
│   │   ├── routes/              # /health, /model/info, /predict, /api/v2/*
│   │   ├── schemas/             # Pydantic request & response contracts
│   │   └── services/            # Model, Explorer, Comparison, Quality, Lab, XAI, Uncertainty, Reports
│   └── tests/                   # Automated pytest suites (unit, API, security, Track A/B, V2)
├── frontend/                    # Next.js 15 (App Router), TypeScript, Tailwind, Recharts, Three.js
│   ├── next.config.mjs          # Global frontend HTTP security response headers
│   ├── package.json             # Dependencies & nested Next.js PostCSS override (8.5.35)
│   ├── public/
│   │   ├── charts/              # Static analysis & evaluation figures
│   │   └── samples/             # 10 V3 sample CSVs + manifest + legacy K01342.01 sample CSV
│   ├── src/
│   │   ├── app/                 # 14 application routes
│   │   ├── components/          # 3D exoplanet hero, charts, SampleLibrary, AppShell
│   │   └── lib/                 # API clients, transient-503 retry helper, CSV validation
│   └── tests/retry.test.mjs     # 9 Node.js unit tests for retry & cancellation behavior
├── ml/
│   ├── models/                  # cnn_1d.py & pure-PyTorch checkpoint_loader.py
│   ├── training/                # Preprocessing v1/v2 & CNN training scripts
│   ├── evaluation/              # Original evaluation pipeline & frozen v1 report
│   └── checkpoints/             # Frozen v1 CNN checkpoint (best_cnn_model.pt) & config
├── scripts/                     # Offline catalogue, selection, extraction & evaluation scripts
├── docs/                        # DATASET_GUIDE.md, Track B protocol amendment v2.0.1, plots
├── data/                        # Tracked lean metadata/metrics; raw FITS/NPZ & V3 archives gitignored
├── requirements.txt             # Full local research & development dependencies
├── requirements-deploy.lock.txt # Locked 28-package CPU-only production dependencies (non-Torch)
├── render.yaml                  # Render Free blueprint (Python 3.11.8, 1 worker)
└── LICENSE                      # MIT License (original ExoSight code & docs only)
```

### Frontend Routes (`14`)

| Route | Purpose | Data Source |
| :--- | :--- | :--- |
| `/` | Hero landing page, 3D WebGL exoplanet & live API/model telemetry | `GET /health`, `GET /model/info` |
| `/overview` | Dataset overview & screening pipeline summary | Bundled static charts/metadata |
| `/performance` | Frozen V1 pilot evaluation charts, confusion matrices & CIs | Bundled static charts/metadata |
| `/methodology` | Data cleaning, BKJD window extraction & CNN architecture | Bundled static charts/metadata |
| `/about` | Platform scope, technology stack & scientific disclaimers | Static |
| `/predict` | CSV / manual `(2 × 101)` screening UI + V3 Sample Library | `POST /predict`, `/samples/*` |
| `/explorer` | Search/filter over `9,564` NASA KOI catalogue entries | `GET /api/v2/explorer*` |
| `/models` | Track A & Track B 5-seed CNN vs. baseline comparison | `GET /api/v2/comparison` |
| `/data-quality` | Acquisition, conservation & split-leakage checks | `GET /api/v2/data-quality` |
| `/explain` | IG, Input × Gradient & Occlusion sensitivity viewer | `POST /api/v2/explain`, `/api/v2/uncertainty/samples*` |
| `/uncertainty` | Homogeneous 5-seed spread & seed-42 check | `POST /api/v2/uncertainty`, `/api/v2/uncertainty/samples*` |
| `/reports` | Standalone print-ready HTML/SVG scientific report | `GET /api/v2/reports/scientific*` |
| `/transit-lab` | Raw / cleaned / phase-folded / transit-centered viewer | `GET /api/v2/transit-lab/*` *(local NPZ only)* |
| `/diagnostics` | 8 heuristic false-positive screening indicators | `GET /api/v2/diagnostics/{koi_id}` *(local NPZ only)* |

---

## Scientific Methodology & Provenance

- **KOI Catalogue:** [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) cumulative table (`data/raw/koi_catalog.csv`, retrieved `2026-12-26`, SHA-256 `D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071`).
  - `9,564` KOI rows across `8,214` unique host stars (`kepid`): **`4,839` `FALSE POSITIVE` (`50.60%`)**, **`2,748` `CONFIRMED` (`28.73%`)**, **`1,977` `CANDIDATE` (`20.67%`)**.
  - **`CANDIDATE` exclusion:** All `CANDIDATE` KOIs are excluded from binary training and evaluation.
- **Kepler DR25 Light Curves:** [STScI / MAST](https://mast.stsci.edu/) Kepler DR25 long-cadence FITS files (`DATA_REL=25`, timestamps in `BKJD = BJD − 2454833.0`). Raw FITS and lossless NPZ archives are excluded from Git.
- **Label provenance caveat (`unverified_cumulative_vs_dr25`):** Light curves are Kepler DR25, while labels and ephemerides originate from the mutable cumulative `koi_disposition` column (`koi_pdisposition` is not present locally). Agreement with DR25-specific Robovetter dispositions has not been independently verified.
- **Target-grouped partitioning & leakage check (V1):** `100` selected targets yielded `99` usable stars after rejecting **`K07025.01` (`KIC 8367298`, `FALSE POSITIVE`)** due to `window_geometry_invalid_for_period_duration` (duration spans `39.5%` of its orbital period). Partitions are strictly grouped by `kepid`: **`69` train / `15` validation / `15` test stars** (`2,175` total extracted windows), with **`train∩val = 0`, `train∩test = 0`, `val∩test = 0` (`leakage_check.passed = true`)**.
- **Window-level vs. target-level evaluation:** Multiple transit windows extracted from the same host star are **correlated** observations; independent generalization is evaluated at the **target (star) level** by aggregating window probabilities per `kepid`.
- **Cluster-bootstrap confidence intervals:** Because stars—not individual windows—are the independent sampling units, 95% confidence intervals are estimated with target-grouped cluster bootstrapping (`2,000` replicates).
- **Model & input representation:**
  - `ExoplanetCNN1D` (`ml/models/cnn_1d.py`): 3 `Conv1d` blocks (`2→32→64→128`), `AdaptiveAvgPool1d`, `Linear(128→64)`, `Dropout(0.3)`, `Linear(64→1)` (`43,681` parameters total).
  - Input tensor `(2, 101)` float32 centered on predicted transit midpoint:
    - Channel 0: `ch0_shape_normalized_flux` (baseline `~0`, transit dip toward `-1`)
    - Channel 1: `ch1_signed_log_relative_flux` (`sign(r) * log1p(|r| * 1e4) / 10`)
  - Runtime loader (`ml/models/checkpoint_loader.py`) loads checkpoints strictly with `torch.load(..., map_location=device, weights_only=True)` without importing scientific plotting or astronomy libraries.

---

## Research Tracks & Verified Metrics

> **Important:** Each track below evaluates a **different cohort and protocol**. Do **not** combine or directly equate metrics across V1, Track A, Track B, and V3. All metrics are reported at fixed threshold **`0.50`** from frozen repository evaluation artifacts.

### 1. V1 Pilot (Frozen Reference — Trained Model Served by `POST /predict`)

- **Cohort:** `99` usable targets (`69` train / `15` val / `15` held-out test stars; `2,175` total windows; `best_epoch = 56`).
- **Held-out test set:** `15` independent stars (`7 CONFIRMED`, `8 FALSE POSITIVE`) / `353` correlated windows (`175 CONFIRMED`, `178 FALSE POSITIVE`).
- **Target-level (`n=15`, mean probability):** Accuracy `0.7333`, Precision `0.6667`, Recall `0.8571`, F1 `0.7500`, Specificity `0.6250`, ROC-AUC `0.7321`, PR-AUC `0.6321`
  - Cluster-bootstrap 95% CIs (`2,000` replicates): Accuracy `[0.4667, 0.9333]`, F1 `[0.4444, 0.9412]`, ROC-AUC `[0.4107, 1.0000]`, PR-AUC `[0.3409, 1.0000]`
- **Window-level (`n=353`, correlated within star):** Accuracy `0.6997`, F1 `0.7225`, ROC-AUC `0.7230`, PR-AUC `0.6231`

### 2. Track A v2 (Matched-Data Preprocessing Audit)

- Reuses the exact **`99` usable V1 targets** across five preprocessing policies (`default_policyA`, `default_policyB`, `default_policyC`, `default_policyD`, `hard_policyB`) with 5 seeds each (`42, 123, 2024, 3407, 7777`). Kept separate from Track B and V3 because the cohort size (`n=99`) and sampling differ.

### 3. Track B v2 (`ExoSight-TrackB-v2.0.1-FROZEN`)

- **Cohort:** Target-uniform sampling excluding Track A stars and raw mixed-disposition stars. `300` acquired stars yielded **`299` usable targets** (`209` train / `45` val / `45` test) after rejecting **`KIC 7117003` (`K03514.01`, `FALSE POSITIVE`, `0` usable windows)**.
- **Held-out test set:** **`45` independent stars (`23 CONFIRMED`, `22 FALSE POSITIVE`)**. `40` completed runs (`5` seeds × CNN + Logistic Regression across `default_policyA`, `default_policyB`, `hard_policyB`, and the exploratory `ch0`-only ablation).
- Source: `data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json` (target-level mean probability, 5-seed `mean ± std_ddof1`):

| Group | Accuracy | F1 | ROC-AUC | PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `primary_cnn\|default_policyA` *(control)* | `0.8489 ± 0.0365` | `0.8590 ± 0.0295` | `0.9111 ± 0.0094` | `0.9017 ± 0.0137` | `0.1286 ± 0.0048` |
| `primary_logreg\|default_policyA` *(control)* | `0.7778 ± 0.0000` | `0.8148 ± 0.0000` | `0.8617 ± 0.0000` | `0.8484 ± 0.0000` | `0.1537 ± 0.0000` |
| `primary_cnn\|default_policyB` *(primary)* | `0.8400 ± 0.0398` | `0.8498 ± 0.0291` | `0.9130 ± 0.0122` | `0.9104 ± 0.0138` | `0.1342 ± 0.0023` |
| `primary_logreg\|default_policyB` *(primary)* | `0.7778 ± 0.0000` | `0.8148 ± 0.0000` | `0.8696 ± 0.0000` | `0.8588 ± 0.0000` | `0.1521 ± 0.0000` |
| `primary_cnn\|hard_policyB` *(exploratory)* | `0.8578 ± 0.0253` | `0.8634 ± 0.0226` | `0.9138 ± 0.0066` | `0.9063 ± 0.0053` | `0.1266 ± 0.0075` |
| `primary_logreg\|hard_policyB` *(exploratory)* | `0.7333 ± 0.0000` | `0.7778 ± 0.0000` | `0.8577 ± 0.0000` | `0.8493 ± 0.0000` | `0.1592 ± 0.0000` |
| `ch0_cnn\|default_policyB` *(ablation)* | `0.8933 ± 0.0290` | `0.8969 ± 0.0308` | `0.9403 ± 0.0163` | `0.9342 ± 0.0211` | `0.1192 ± 0.0046` |
| `ch0_logreg\|default_policyB` *(ablation)* | `0.8222 ± 0.0000` | `0.8462 ± 0.0000` | `0.9111 ± 0.0000` | `0.9144 ± 0.0000` | `0.1466 ± 0.0000` |

*Note: Track B random splitting placed shallower false positives in validation than test (and all 4 `multi_koi_fp` stars in train), contributing to a validation–test ROC-AUC gap for depth-sensitive models.*

### 4. V3 Independent Holdout Evaluation (Frozen V1 CNN)

- **Purpose & isolation:** Independently acquired **`50`-star Kepler DR25 holdout cohort** (`25 CONFIRMED`, `25 FALSE POSITIVE`; `1,155` extracted windows: `588 CONFIRMED`, `567 FALSE POSITIVE`), evaluated **strictly with the frozen V1 checkpoint** (`ml/checkpoints/best_cnn_model.pt`, `best_epoch = 56`, identical SHA-256 before and after inference). **V3 was never used to train, tune, or select any model.**
- **Local archive note:** Raw V3 FITS/NPZ files (`data/raw_v3/`), acquisition metadata (`data/metadata_v3/`), and full processed V3 evaluation artifacts (`data/processed_v3/`) are intentionally gitignored and preserved locally; `10` curated representative sample CSVs and their manifest are published in `frontend/public/samples/`.
- **Recorded target-level metrics (`n=50`, mean probability, threshold `0.50`):** Accuracy `0.6400`, Balanced Accuracy `0.6400`, Precision `0.5946`, Recall `0.8800`, Specificity `0.4000`, F1 `0.7097`, ROC-AUC `0.6624`, PR-AUC `0.6802`, Brier `0.2517` (`TN=10, FP=15, FN=3, TP=22`)
  - Target-grouped cluster-bootstrap 95% CIs (`2,000` replicates, seed `20261229`): Accuracy `[0.5200, 0.7800]`, F1 `[0.5660, 0.8286]`, ROC-AUC `[0.5025, 0.8048]`, PR-AUC `[0.5032, 0.8360]`
- **Recorded window-level metrics (`n=1,155`, correlated within star):** Accuracy `0.6416`, F1 `0.6987`, ROC-AUC `0.6902`, PR-AUC `0.6902`, Brier `0.2688` (`TN=261, FP=306, FN=108, TP=480`)

---

## Authentic V3 NASA Kepler Sample Library

Published under `frontend/public/samples/` and rendered interactively on **`/predict`**, the **NASA Kepler Sample Library** provides **`10` authentic preprocessed DR25 windows** from **`10` distinct KIC host stars** (`5 CONFIRMED`, `5 FALSE POSITIVE`). It intentionally includes both **correctly classified (`6`)** and **misclassified (`4`)** targets from the frozen V1 evaluation to demonstrate realistic model behavior rather than cherry-picked successes.

| KOI | KIC | Archival KOI Label | Target Mean Prob. | Single-Window Prob. | Target Outcome | CSV Filename |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `K00875.01` | `7135852` | `CONFIRMED` | `0.9987` | `0.9998` | Correct (TP) | `v3_confirmed_k00875_01_kic7135852.csv` |
| `K02910.01` | `4483138` | `CONFIRMED` | `0.8852` | `0.9316` | Correct (TP) | `v3_confirmed_k02910_01_kic4483138.csv` |
| `K02545.01` | `9696358` | `CONFIRMED` | `0.5332` | `0.5092` | Correct (TP, borderline) | `v3_confirmed_k02545_01_kic9696358.csv` |
| `K03403.01` | `11754430` | `CONFIRMED` | `0.3502` | `0.3016` | Misclassified (FN) | `v3_confirmed_k03403_01_kic11754430.csv` |
| `K03680.01` | `9025971` | `CONFIRMED` | `0.0050` | `0.0052` | Misclassified (FN) | `v3_confirmed_k03680_01_kic9025971.csv` |
| `K06376.01` | `3973002` | `FALSE POSITIVE` | `<0.0001` | `<0.0001` | Correct (TN) | `v3_false_positive_k06376_01_kic3973002.csv` |
| `K00969.01` | `4044005` | `FALSE POSITIVE` | `0.0635` | `0.0014` | Correct (TN) | `v3_false_positive_k00969_01_kic4044005.csv` |
| `K07958.01` | `9710611` | `FALSE POSITIVE` | `0.4595` | `0.4928` | Correct (TN, borderline) | `v3_false_positive_k07958_01_kic9710611.csv` |
| `K03016.01` | `10617638` | `FALSE POSITIVE` | `0.5167` | `0.4743` | Misclassified (FP, borderline) | `v3_false_positive_k03016_01_kic10617638.csv` |
| `K05691.01` | `9543302` | `FALSE POSITIVE` | `0.9508` | `0.9891` | Misclassified (FP) | `v3_false_positive_k05691_01_kic9543302.csv` |

- **Provenance manifest:** `frontend/public/samples/v3_sample_library_manifest.json` records each sample's KIC/KOI IDs, orbital period, duration, catalogue depth, epoch index, target window count, both target-mean and single-window V1 screening outputs, CSV SHA-256 hash, educational category, and the `unverified_cumulative_vs_dr25` caveat.
- **Archival labels vs. predictions:** Sample cards visually and textually separate NASA's archival KOI disposition from the frozen V1 CNN's screening score; cards do not auto-call the API.
- **Legacy sample CSV (separate):** `frontend/public/samples/real_validation_window_sample.csv` (`K01342.01`, `KIC 4275721`, `CONFIRMED`, V1 validation window) remains available separately via the shortcut download link on `/predict`.

---

## Prediction Workflow

The **`/predict`** console submits a single preprocessed `(2 × 101)` transit window to `POST /predict` and displays the live API response without placeholder predictions.

1. **Input modes:** Choose **Upload CSV** or **Manual Entry** (two text fields accepting comma-, whitespace-, or newline-separated finite numbers).
2. **Supported CSV layouts (`frontend/src/lib/validation.ts`):**
   - **Column layout:** `101` data rows with header `ch0_shape_normalized_flux,ch1_signed_log_relative_flux` (optionally preceded by `index`, `bin`, or `t`), or exactly `2` numeric columns (with or without header).
   - **Row layout:** Exactly `2` rows of `101` comma-separated finite numbers (Row 1 = Channel 0, Row 2 = Channel 1).
3. **Strict validation & limits:**
   - Rejects raw Kepler FITS files (`.fits`, `.fit`, `.fz`) both client- and server-side.
   - Rejects non-`.csv` extensions, empty files, binary/null-byte files, wrong row/column counts, non-numeric entries, and `NaN` / `Inf` / `-Inf`.
   - Enforces a **`256 KB`** client-side CSV upload limit (`MAX_UPLOAD_BYTES`) and a **`2 MiB` (`2,097,152` bytes)** server-side `POST /predict` request-body limit.
4. **Interpreting outputs:** The backend returns sigmoid probabilities (`probability_positive`, `probability_negative`) alongside the fixed threshold **`0.50`**. Scores `>= 0.50` map to training-label class `1` (`CONFIRMED`); scores `< 0.50` map to class `0` (`FALSE POSITIVE`). These are uncalibrated screening scores reflecting similarity to archival KOI training labels—not confirmation or disproof of a planet.

---

## Security, Reliability & CI

The following protections are implemented and verified in the deployed configuration. They represent defense-in-depth engineering controls—not a guarantee of complete security.

- **HTTP security headers & HSTS (`backend/app/middleware.py`, `frontend/next.config.mjs`):**
  - Both frontend (`/:path*`) and backend emit `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: camera=(), microphone=(), geolocation=()`.
  - Backend emits `Cache-Control: no-store` on `/health`, `/predict`, `/api/v2/explain`, `/api/v2/uncertainty`, and `/api/v2/uncertainty/*`.
  - Backend emits `Strict-Transport-Security: max-age=31536000` only when HTTPS is established directly (`scheme == "https"`) or via a single comma-free `X-Forwarded-Proto: https` header while `TRUST_PROXY_HEADERS=true`.
  - `GET /api/v2/reports/scientific/html` omits `X-Frame-Options` and applies a scoped CSP (`default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors https://exo-sight-mu.vercel.app`) restricting embedding strictly to the production Vercel origin.
- **CORS allowlist (`backend/app/config.py`):** Configured via `CORS_ORIGINS` (comma-separated exact HTTPS origins, wildcard `*` rejected, `allow_credentials=False`, localhost defaults when unset).
- **Proxy header trust (`TRUST_PROXY_HEADERS`):** Defaults to `false` locally (all forwarding headers ignored). Set to `true` in `render.yaml` behind Cloudflare/Render so client-IP rate limiting trusts only a single validated `CF-Connecting-IP` value (never falling back to `X-Forwarded-For`).
- **Request-body size limits:** Pure-ASGI streaming enforcement returning HTTP `413` — **`2 MiB`** on `POST /predict`, **`128 KiB`** on `POST /api/v2/explain` and `POST /api/v2/uncertainty`.
- **Rate limiting:** Dependency-free per-IP in-memory token bucket (`60 s` window, bounded to `10,000` keys) — **`60/min`** general, **`20/min`** prediction, **`10/min`** expensive analysis/report routes.
- **Concurrency admission control:** Per-process limit of **`1` concurrent expensive operation** (`MAX_CONCURRENT_EXPENSIVE_REQUESTS=1`) for analysis/report routes.
- **Transient `503` retry UX (`frontend/src/lib/retry.ts`, `frontend/src/lib/api.ts`):** At most **`1` automatic retry** with a fixed **`2,000 ms` delay** strictly for transient HTTP `503` responses (never retries `disabled_on_free_tier`, `4xx`, `429`, `500`, timeouts, or user-aborted requests; clears pending timers immediately on `AbortSignal`). Remote timeouts are `45 s` (`50 s` for `/predict`), with manual `Retry` buttons on the V2 API pages.
- **GitHub Actions CI (`.github/workflows/ci.yml`) & CodeQL:**
  - **Backend job (`ubuntu-24.04`, Python `3.11.8`):** Installs `requirements-deploy.lock.txt` + `torch==2.16.0+cpu` + `pip check`, then runs the clean-checkout 7-file pytest suite (excluding 4 tests that depend on gitignored local `X_val.npy`).
  - **Frontend job (`ubuntu-latest`, Node.js `22`):** Runs `npm ci`, PostCSS override check (`8.5.35` resolved under `next`, no `8.4.31`), `npm run lint`, `npx tsc --noEmit`, `node --test tests/retry.test.mjs`, `npm run build`, blocking `npm audit --omit=dev --audit-level=high`, and informational `npm audit --audit-level=moderate`.
  - **CodeQL:** Runs static code scanning on repository pushes and pull requests via GitHub default setup.

---

## Local Development

Run commands from the repository root. *(On Windows PowerShell, use `npm.cmd` if execution policy blocks `npm.ps1`.)*

### 1. Backend (FastAPI + PyTorch CPU)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

*(By default locally, `ENABLE_LIGHTCURVE_LAB=true`, `FREE_TIER_MODE=false`, and `TRUST_PROXY_HEADERS=false`.)*

### 2. Frontend (Next.js 15)

Copy `frontend/.env.example` to `frontend/.env.local` (defaults to `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`), then run:

```bash
cd frontend
npm install        # or: npm.cmd install
npm run dev        # http://127.0.0.1:3000
```

Production verification check:

```bash
npm run lint && npx tsc --noEmit && node --test tests/retry.test.mjs && npm run build
```

---

## Deployment Profile (Render Free & Vercel)

The backend is deployed on **Render Free** (`exosight-api`, Linux Python `3.11.8`, region `oregon`, `healthCheckPath: /health`, `autoDeploy: true`) using [render.yaml](render.yaml), and the frontend is deployed on **Vercel Hobby**. Render deployments using the locked CPU-only build below are live and healthy.

**Exact Render build command (`render.yaml`):**

```bash
pip install --no-cache-dir --only-binary=:all: -r requirements-deploy.lock.txt && pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.16.0+cpu" && pip check
```

**Exact Render start command (`render.yaml`):**

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --workers 1
```

- **Production environment variables (`render.yaml`):**
  - `PYTHON_VERSION=3.11.8`
  - `ENABLE_LIGHTCURVE_LAB=false` (skips heavy astronomy/plotting imports; serves honest HTTP `503` stubs with `reason: "disabled_on_free_tier"` on `/api/v2/transit-lab/*` and `/api/v2/diagnostics/*`)
  - `FREE_TIER_MODE=true` (enables bounded runtime caches for XAI and uncertainty services)
  - `TRUST_PROXY_HEADERS=true` (enables single-value `CF-Connecting-IP` extraction for rate limiting and single-value `X-Forwarded-Proto: https` check for HSTS)
  - `CORS_ORIGINS=https://exo-sight-mu.vercel.app` (exact origin, configured in Render dashboard with `sync: false`)

---

## Testing & Verification Snapshot

Results below reflect the recorded security implementation verification and latest recorded production security audit, and are **not** permanent guarantees across future dependency or environment changes:

- **Backend pytest suite (full local environment):** **`171` passing tests** (`2` third-party warnings). GitHub Actions CI runs a clean-checkout 7-file subset (excluding tests that require gitignored local `X_val.npy`).
- **Frontend retry unit tests (`node --test tests/retry.test.mjs`):** **`9` passing tests** (executed in CI).
- **Frontend dependency audit (`npm audit`):** **`0` reported vulnerabilities across `455` dependencies** at the time of the latest recorded production security audit (including the targeted nested override `"next": { "postcss": "8.5.35" }` in `frontend/package.json`).

Run locally:

```bash
# Backend (full local env)
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider backend/tests -q

# Frontend retry unit tests
cd frontend && node --test tests/retry.test.mjs
```

---

## Scientific Limitations

1. **Screening only:** High scores indicate similarity to archival `CONFIRMED` KOI windows in the training cohort, never planet confirmation.
2. **Small independent test sets:** V1 has `15` held-out test stars, Track B has `45` (`23` confirmed, `22` false positive), and the independent V3 holdout has `50` (`25` confirmed, `25` false positive). Window-level observations from the same host star are correlated.
3. **Label provenance:** Uses cumulative `koi_disposition` (`unverified_cumulative_vs_dr25`), not independently reconciled DR25 Robovetter dispositions.
4. **Ensemble spread ≠ calibrated error probability:** Five-seed disagreement reflects initialization variability on the same frozen training cohort, not confidence intervals for planet existence.
5. **Folded diagnostics (local lab):** Un-stitched multi-quarter `PDCSAP_FLUX` normalized with a single global median can exhibit quarter-to-quarter baseline offsets affecting scatter and odd/even depth differences.
6. **External astrophysical checks unavailable:** Pixel-level centroid shifts (TPFs), radial velocities, high-resolution imaging / Gaia RUWE, and stellar parameters (`Teff`, `log g`, `R★`, `M★`) are absent from the local KOI CSV.

---

## Repository Scope

- The repository contains **308 tracked files after inclusion of the two screenshots in `docs/screenshots/`** (`306` tracked prior to staging them): application code, tests, CI workflow, docs, screenshots, static dashboard charts, `10` authentic V3 sample CSVs + provenance manifest, the legacy `real_validation_window_sample.csv`, frozen V1 + Track B CNN checkpoints (`ml/checkpoints/best_cnn_model.pt` and `20` Track B `.pt` files), and lightweight metadata/metrics files required by the deployed routes.
- Large raw archives—Kepler DR25 FITS files, lossless NPZ archives, and local V3 raw/metadata/processed directories (`data/raw_v3/`, `data/metadata_v3/`, `data/processed_v3/`)—are excluded via `.gitignore`.
- Core scientific artifacts are preserved read-only and verified via SHA-256 manifests (`data/metadata_v2/trackA/koi_provenance_v2.json`, `data/metadata_v2/trackB/trackB_selection_manifest_v2.json`, `data/processed_v2/trackB/trackB_stageB3_summary.json`, `data/evaluation_v2/trackB/stageB4/preflight/preflight_integrity_report.json`).

---

## License & Data Attribution

- **Original ExoSight Code (`MIT License`):** Original software and documentation authored for ExoSight are licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Jashandeep Singh Gill`).
- **NASA & STScI Data Exclusions:** Astronomical catalogue records and Kepler light-curve observations sourced from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and [STScI/MAST](https://mast.stsci.edu/) are **not** relicensed by this repository. Applicable NASA/STScI attribution and citation requirements continue to apply.
- **Third-Party Dependencies:** All third-party Python and JavaScript libraries remain governed by their respective open-source licenses.
- **No Ownership Claim:** No ownership claim is made over NASA, STScI/MAST, or third-party materials.
