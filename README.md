# ExoSight

**ExoSight** is an independent deep-learning and scientific analytics platform for automated screening of NASA Kepler Objects of Interest (KOI) transit light curves. It pairs a lightweight PyTorch 1D Convolutional Neural Network (`ExoplanetCNN1D`) and reproducible evaluation pipelines with a FastAPI research API and a 14-route Next.js interactive dashboard.

> **Scientific Screening Disclaimer:** Every score produced by ExoSight is an automated screening output from experimental models trained on limited subsets of NASA Kepler observations. Predictions do **not** constitute scientific confirmation of an exoplanet and do not rule out astrophysical false positives. Throughout the datasets, API, UI, and reports, archival **`CONFIRMED`**, **`CANDIDATE`**, and **`FALSE POSITIVE`** KOI labels are strictly separated.

---

## Key Capabilities

- **Dual-channel 1D CNN screening (`POST /predict`):** Classifies preprocessed `(2, 101)` transit windows on CPU using `ExoplanetCNN1D` (`43,681` parameters, threshold `0.50`, `torch.inference_mode()`).
- **Candidate Explorer (`/explorer`):** Read-only search, filter, and sort across all `9,564` frozen NASA KOI cumulative catalogue rows (`8,214` unique host stars) with Track A / Track B membership provenance.
- **Model Comparison Laboratory (`/models`):** Side-by-side read-only view of frozen Track A (`n=99`) and Track B (`n=299`) five-seed CNN vs. Logistic Regression evaluations, validation/test splits, and the channel-0-only ablation.
- **Data Quality Monitor (`/data-quality`):** Cached summary checks over Track A / Track B acquisition, preprocessing cadence conservation, and split-leakage reports.
- **Explainable AI (`/explain`):** Pure native-PyTorch local attribution (`Integrated Gradients` using the midpoint rule with default `128` steps, `Input × Gradient`, and sliding-window `Occlusion`) across frozen checkpoints. Attribution reflects model sensitivity, not physical transit causality.
- **Prediction Uncertainty Engine (`/uncertainty`):** Homogeneous 5-seed ensembles (seeds `42, 123, 2024, 3407, 7777`; no MC Dropout) with exact SHA-256 window lookup for live seed-42 verification against frozen Track B test predictions.
- **Zero-dependency Scientific Reports (`/reports`):** Dynamically generated JSON and print-ready HTML/SVG reports (`Print → Save as PDF`) with inline SVG charts and mandatory scientific disclosures.
- **Transit Analysis Lab (`/transit-lab`) & False-Positive Diagnostics (`/diagnostics`):** Full raw, cleaned, phase-folded, and transit-centered inspection plus 8 heuristic astrophysical screening indicators when the local DR25 lossless NPZ archive (`~445 MB`) is present and `ENABLE_LIGHTCURVE_LAB=true`.

---

## Architecture Overview

```text
EXOPLANET-DETECTION/
├── backend/                     # FastAPI inference & read-only research API
│   ├── app/
│   │   ├── config.py            # Paths, feature flags, CORS_ORIGINS, disclaimers
│   │   ├── main.py              # Lifespan loader, conditional lab imports, 503 stubs
│   │   ├── routes/              # /health, /model/info, /predict, /api/v2/*
│   │   ├── schemas/             # Pydantic request & response contracts
│   │   └── services/            # Model, Explorer, Comparison, Quality, Lab, XAI, Uncertainty, Reports
│   └── tests/                   # 112 automated tests (preprocessing, CNN, API, Track A/B, V2, flags)
├── frontend/                    # Next.js 15 (App Router), TypeScript, Tailwind, Recharts, Three.js
│   ├── public/                  # Read-only analysis charts & real_validation_window_sample.csv
│   └── src/
│       ├── app/                 # 14 application routes
│       ├── components/          # 3D exoplanet hero (WebGL + fallback), charts, AppShell
│       └── lib/                 # Env-driven API clients, cold-start timeouts, CSV validation
├── ml/
│   ├── models/                  # cnn_1d.py & pure-PyTorch checkpoint_loader.py
│   ├── training/                # Preprocessing v1/v2 & CNN training scripts
│   ├── evaluation/              # Original evaluation pipeline & frozen v1 report
│   └── checkpoints/             # Frozen v1 CNN checkpoint (best_cnn_model.pt) & metadata
├── scripts/                     # Offline catalogue download, selection, extraction, evaluation scripts
├── docs/                        # Dataset guide, Track B protocol amendment v2.0.1, plots
├── data/                        # Lean runtime subset tracked; raw FITS/NPZ archives excluded from Git
├── requirements.txt             # Full local dev & research dependencies
├── requirements-deploy.txt      # Slimmed CPU-only production dependencies (free-tier profile)
└── render.yaml                  # Render Free blueprint (Python 3.11.8, 1 worker, lab disabled)
```

### Frontend Routes (`14`)

| Route | Purpose | Data Source |
| :--- | :--- | :--- |
| `/` | Interactive landing view & live API/model telemetry | `GET /health`, `GET /model/info` |
| `/overview` | Dataset overview & screening pipeline summary | Bundled static charts/metadata |
| `/performance` | Frozen v1 pilot evaluation charts & metrics | Bundled static charts/metadata |
| `/methodology` | Data cleaning, window extraction & CNN architecture | Bundled static charts/metadata |
| `/about` | Platform scope, technology stack & scientific disclaimers | Static |
| `/predict` | CSV / manual `(2 × 101)` transit window screening UI | `POST /predict` |
| `/explorer` | Search/filter over `9,564` NASA KOI catalogue entries | `GET /api/v2/explorer*` |
| `/models` | Track A & Track B 5-seed CNN vs. baseline comparison | `GET /api/v2/comparison` |
| `/data-quality` | Acquisition, conservation & split-leakage checks | `GET /api/v2/data-quality` |
| `/explain` | IG, Input × Gradient & Occlusion sensitivity viewer | `POST /api/v2/explain`, `/api/v2/uncertainty/samples*` |
| `/uncertainty` | Homogeneous 5-seed spread & seed-42 check | `POST /api/v2/uncertainty`, `/api/v2/uncertainty/samples*` |
| `/reports` | Standalone print-ready HTML/SVG scientific report | `GET /api/v2/reports/scientific*` |
| `/transit-lab` | Raw / cleaned / phase-folded / transit-centered viewer | `GET /api/v2/transit-lab/*` *(local NPZ profile)* |
| `/diagnostics` | 8 heuristic false-positive screening indicators | `GET /api/v2/diagnostics/{koi_id}` *(local NPZ profile)* |

---

## Data Provenance & Experimental Methodology

### Source Data
- **KOI Catalogue:** [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) cumulative table (`data/raw/koi_catalog.csv`, retrieved `2026-12-26`, SHA-256 `D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071`).
  - `9,564` KOI rows across `8,214` unique Kepler host stars (`kepid`): **`4,839` `FALSE POSITIVE` (`50.60%`)**, **`2,748` `CONFIRMED` (`28.73%`)**, **`1,977` `CANDIDATE` (`20.67%`)**.
  - `CANDIDATE` KOIs are excluded from binary training and evaluation.
  - **Label provenance caveat (`unverified_cumulative_vs_dr25`):** Light curves are Kepler DR25 (`DATA_REL=25`), while labels and ephemerides come from the mutable cumulative `koi_disposition` column (`koi_pdisposition` is not present locally). Alignment with DR25-specific Robovetter dispositions has not been verified.
- **Light Curves:** [STScI / MAST](https://mast.stsci.edu/) Kepler DR25 long-cadence FITS observations (timestamps in `BKJD = BJD − 2454833.0`). Raw FITS and lossless NPZ archives are preserved locally and excluded from Git.

### Model & Input Representation
- **Architecture:** `ExoplanetCNN1D` (`ml/models/cnn_1d.py`) — 3 `Conv1d` blocks (`2→32→64→128`), `AdaptiveAvgPool1d`, `Linear(128→64)`, `Dropout(0.3)`, `Linear(64→1)` (`43,681` parameters total).
- **Input Tensor:** `(2, 101)` float32 window centered on predicted transit epoch:
  - Channel 0: `ch0_shape_normalized_flux` (shape-normalized transit profile, baseline `~0`, dip toward `-1`)
  - Channel 1: `ch1_signed_log_relative_flux` (`sign(r) * log1p(|r| * 1e4) / 10`)
- **Runtime Loader:** `ml/models/checkpoint_loader.py` loads frozen checkpoints strictly with `torch.load(..., map_location=device, weights_only=True)` without importing Matplotlib, scikit-learn, SciPy, Pandas, Astropy, or Lightkurve.

### Experimental Tracks
- **V1 Pilot (frozen reference):** `100` selected targets (`99` usable; `69` train / `15` val / `15` test stars; `2,175` windows), target-grouped split, best epoch `56`, zero host-star overlap.
- **Track A v2 (matched-data audit):** Reuses the exact `99` usable v1 targets across five preprocessing policies (`default_policyA`, `default_policyB`, `default_policyC`, `default_policyD`, `hard_policyB`) with 5 seeds each (`42, 123, 2024, 3407, 7777`).
- **Track B v2 (`ExoSight-TrackB-v2.0.1-FROZEN`):** Target-uniform sampling excluding Track A stars and raw mixed-disposition stars (`300` acquired stars, `299` usable after `KIC 7117003` rejection; `45` independent held-out test stars: `23 CONFIRMED`, `22 FALSE POSITIVE`). Representative KOI rule: uncapped `4 × T_dur` window first, then lexicographically smallest `kepoi_name`. `40` completed runs (`5` seeds × CNN + Logistic Regression across `default_policyA`, `default_policyB`, `hard_policyB`, and the exploratory `ch0`-only ablation).

---

## Verified Held-Out Test Metrics (Threshold `0.50`)

All values below are read directly from the frozen repository evaluation artifacts (`ml/evaluation/evaluation_report.json` and `data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json`).

### V1 Pilot (`15` independent test stars / `353` correlated windows)
- **Target-level (`n=15`, mean probability):** Accuracy `0.7333`, Precision `0.6667`, Recall `0.8571`, F1 `0.7500`, Specificity `0.6250`, ROC-AUC `0.7321`, PR-AUC `0.6321`
  - Cluster-bootstrap 95% CIs (`2,000` replicates): Accuracy `[0.4667, 0.9333]`, F1 `[0.4444, 0.9412]`, ROC-AUC `[0.4107, 1.0000]`, PR-AUC `[0.3409, 1.0000]`
- **Window-level (`n=353`, correlated within star):** Accuracy `0.6997`, F1 `0.7225`, ROC-AUC `0.7230`, PR-AUC `0.6231`

### Track B v2 (`45` independent test stars, target-level mean probability, 5-seed `mean ± std_ddof1`)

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

*Note: Track A and Track B evaluate different cohorts (`n=99` vs `n=299`) and are not directly interchangeable. Window-level observations from the same host star are correlated. Track B random splitting assigned shallower false positives to validation than test, contributing to a validation–test ROC-AUC gap for depth-sensitive models.*

---

## Local Development

Run all commands from the repository root. *(On Windows PowerShell, use `npm.cmd` if execution policy blocks `npm.ps1`.)*

### 1. Backend (FastAPI + PyTorch CPU)

```bash
# Create and activate a Python 3.11 virtual environment, then install full deps
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are served at `http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/redoc`.

### 2. Frontend (Next.js 15)

Copy `frontend/.env.example` to `frontend/.env.local` (defaults to `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000`), then run:

```bash
cd frontend
npm install        # or: npm.cmd install
npm run dev        # or: npm.cmd run dev -> http://127.0.0.1:3000
```

Production check:

```bash
npm run lint && npm run build
```

### 3. Tests

```bash
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider backend/tests -q
```

Verified suite result: **`112 passed, 2 warnings`** (pre-existing third-party deprecation/optional-dependency warnings in `starlette.testclient` and `lightkurve.prf`).

---

## Free-Tier Deployment Profile

The repository includes `requirements-deploy.txt` and `render.yaml` configured for zero-budget hosting (Vercel Hobby for `frontend/`, Render Free for `backend/`):

- **Environment flags (Render Free profile):**
  - `ENABLE_LIGHTCURVE_LAB=false` — skips importing `lightkurve`, `astropy`, `scipy`, `sklearn`, and `matplotlib`. `/api/v2/transit-lab/*` and `/api/v2/diagnostics/*` remain registered and return an honest HTTP `503` (`reason: "disabled_on_free_tier"`) with zero fabricated data.
  - `FREE_TIER_MODE=true` — bounds runtime caches (`XAIServiceV2` max `2` cached models, `UncertaintyServiceV2` max `1` cached 5-seed group).
  - `CORS_ORIGINS` — comma-separated exact HTTPS origins (defaults to localhost when unset; rejects wildcard `*`; `allow_credentials=False`).
- **Local defaults (unset):** `ENABLE_LIGHTCURVE_LAB=true`, `FREE_TIER_MODE=false` — full local behavior unchanged.
- **CPU-only PyTorch build (`render.yaml`):** Installs `torch>=2.1,<3.0` from `https://download.pytorch.org/whl/cpu` first, then installs `requirements-deploy.txt` with `--workers 1`.
- **Measured local memory impact (Windows 11, Python `3.11.8`, `torch 2.16.0+cpu`):**
  - Lifespan startup: `397.9 MB` → **`260.0 MB` WS** (`-137.9 MB`)
  - Peak after `/predict`, `/explorer`, `/comparison`, `/data-quality`, `/explain` (`ig_steps=128`), `/uncertainty` (5-seed), and `/reports/html`: `450.6 MB` → **`305.3 MB` PeakWS** (`-145.3 MB`)
  - *Caveat:* Linux container wheel installation and Render Free `512 MB` RAM headroom have not yet been verified in a live Linux deployment.

---

## Scientific Limitations & Disclaimers

1. **Screening only:** High scores indicate similarity to archival `CONFIRMED` KOI windows in the training cohort, never planet confirmation.
2. **Small independent test sets:** Track A has `15` held-out test stars; Track B has `45` held-out test stars (`23` confirmed, `22` false positive). Multi-window counts are correlated within each star.
3. **Label provenance:** Uses cumulative `koi_disposition` (`unverified_cumulative_vs_dr25`), not independently reconciled DR25 Robovetter labels.
4. **Ensemble spread:** Five-seed disagreement reflects initialization variability on the same frozen training cohort — not calibrated prediction-error probability or confidence intervals for planet existence.
5. **Folded diagnostics (local lab):** Un-stitched multi-quarter `PDCSAP_FLUX` normalized with a single global median can exhibit quarter-to-quarter baseline offsets affecting scatter and odd/even depth differences.
6. **External diagnostics unavailable:** Pixel-level centroid shifts (TPFs), radial velocities, high-resolution imaging / Gaia RUWE, and stellar parameters (`Teff`, `log g`, `R★`, `M★`) are absent from the local 7-column KOI CSV.

---

## Reproducibility & Repository Scope

- The tracked repository contains **273 files (`22.70 MiB`)**: source code, tests, docs, static dashboard charts, authentic sample CSV (`frontend/public/samples/real_validation_window_sample.csv`), frozen v1 + Track B CNN checkpoints (`ml/checkpoints/best_cnn_model.pt` and `20` Track B `.pt` files), and the exact lightweight metadata/metrics JSONs and CSVs required by the 12 free-tier routes.
- Large archival Kepler DR25 FITS files (`~2.7 GB`) and raw lossless NPZ archives (`~445 MB`) are intentionally excluded via `.gitignore` and can be re-acquired from NASA Exoplanet Archive / STScI MAST using the offline scripts in `scripts/`.
- Core scientific artifacts are preserved read-only and verified via SHA-256 manifests (`data/metadata_v2/trackA/koi_provenance_v2.json`, `data/metadata_v2/trackB/trackB_selection_manifest_v2.json`, `data/processed_v2/trackB/trackB_stageB3_summary.json`, `data/evaluation_v2/trackB/stageB4/preflight/preflight_integrity_report.json`).

---

## Data Attribution & Licensing

- **Original ExoSight Code (`MIT License`):** Original software and documentation authored for ExoSight are licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Jashandeep Singh Gill`).
- **NASA & STScI Data Exclusions:** Astronomical catalogue records and Kepler light-curve observations sourced from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and [STScI/MAST](https://mast.stsci.edu/) are **not** relicensed by this repository. Applicable NASA/STScI attribution and citation requirements continue to apply.
- **Third-Party Dependencies:** All third-party Python and JavaScript libraries remain governed by their respective open-source licenses (predominantly MIT, BSD-2/3-Clause, Apache-2.0, and ISC).
- **No Ownership Claim:** No ownership claim is made over NASA, STScI/MAST, or third-party materials.
