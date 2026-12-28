# NASA Kepler KOI Dataset Guide

## 1. Source & Download Provenance

| Field | Value |
| :--- | :--- |
| **Source** | NASA Exoplanet Archive — Kepler Objects of Interest (KOI) Cumulative Table |
| **Access Method** | Official Table Access Protocol (TAP) CSV endpoint |
| **Endpoint** | `https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+kepid%2Ckepoi_name%2Ckoi_disposition%2Ckoi_period%2Ckoi_time0bk%2Ckoi_duration%2Ckoi_depth+from+cumulative&format=csv` |
| **Local File** | `data/raw/koi_catalog.csv` |
| **Download Date (UTC)** | `2026-12-26T09:19:01Z` (exact timestamp recorded in `data/metadata/koi_download_info.json`) |
| **HTTP Status** | `200 OK` |
| **File Size** | `651,743` bytes (`636.5 KB`) |
| **Total Records** | `9,564` rows × `7` columns |
| **Complete Physically Valid Rows** | `9,200` / `9,564` |

> **Authenticity Notice:** No synthetic records or fabricated labels were created. The CSV in `data/raw/koi_catalog.csv` is the unmodified response returned by the NASA Exoplanet Archive.

---

## 2. What Is the KOI Catalogue?

During its primary mission (2009–2013), NASA's **Kepler Space Telescope** continuously monitored the brightness of more than 150,000 stars in the Cygnus–Lyra region of the sky to search for periodic dips in starlight caused by orbiting planets passing in front of their host stars (the **transit method**).

When the Kepler pipeline detected a repeating, transit-like dimming event, it was recorded as a **Threshold Crossing Event (TCE)**. After initial vetting to remove obvious noise, surviving signals were catalogued as **Kepler Objects of Interest (KOIs)** and assigned an archive disposition through follow-up analysis, statistical validation, and ground-based observations.

The **cumulative KOI table** combines dispositions and fitted transit parameters across Kepler data releases into one authoritative reference catalogue.

---

## 3. Identifiers: Kepler Target ID vs. KOI Identifier

### Kepler Target ID (`kepid`)
- An integer identifier from the **Kepler Input Catalog (KIC)** that uniquely identifies a **star** observed by Kepler (e.g., `10797460`).
- **One star can host multiple KOIs.** In this downloaded catalogue:
  - Total KOI rows: **`9,564`**
  - Unique stars (`kepid`): **`8,214`**
  - Stars hosting multiple KOIs: **`938`** (maximum **`7`** KOIs on a single star)

> **Why this matters for Machine Learning:**
> 1. **Labeling integrity:** Never assign a single star-level label to every signal from that star — each KOI has its own disposition, period, and transit epoch.
> 2. **Preventing data leakage:** In Phase 4, train/validation/test splits **must be grouped by `kepid`** so light-curve segments from the same star never appear in both training and testing sets.

### KOI Identifier (`kepoi_name`)
- A string identifier for a **specific transit signal** associated with a star, formatted as `K<star_number>.<signal_number>` (e.g., `K00752.01`, `K00752.02`).
- In this catalogue, all **`9,564`** `kepoi_name` values are unique.

---

## 4. Understanding `koi_disposition` Classes

| Class | Count | Share | Scientific Meaning |
| :--- | ---: | ---: | :--- |
| **`CONFIRMED`** | `2,748` | `28.73%` | Verified as a real exoplanet through follow-up observations (e.g., radial velocity, transit timing variations) or rigorous statistical validation. |
| **`CANDIDATE`** | `1,977` | `20.67%` | Shows transit-like characteristics consistent with a planet, but **not yet scientifically confirmed** or definitively ruled out. |
| **`FALSE POSITIVE`** | `4,839` | `50.60%` | Not a planet — caused by astrophysical impostors (such as eclipsing binary stars or background eclipsing binaries) or instrumental/systematic artifacts. |

> **Scientific Responsibility Rule:**
> - **A `CANDIDATE` is not a confirmed planet.**
> - **A deep learning model prediction is not scientific confirmation.** It only estimates similarity to transit-like patterns learned from historical Kepler data.
> - During binary classification training (Phase 5), we must explicitly document how `CONFIRMED`, `CANDIDATE`, and `FALSE POSITIVE` rows are handled (for example, training strictly on high-confidence `CONFIRMED` vs. `FALSE POSITIVE` labels, and keeping `CANDIDATE` objects clearly separated for exploratory inference rather than treating them as ground-truth planets).

---

## 5. Required Column Definitions

| Column | Type | Unit | Description | Missing / Invalid in Current File |
| :--- | :--- | :--- | :--- | :--- |
| `kepid` | Integer | ID | Unique Kepler Input Catalog star identifier. | `0` missing / `0` invalid |
| `kepoi_name` | String | ID | Unique Kepler Object of Interest signal identifier (e.g., `K00752.01`). | `0` missing / `0` duplicates |
| `koi_disposition` | String | Category | Official NASA classification: `CONFIRMED`, `CANDIDATE`, or `FALSE POSITIVE`. | `0` missing / `0` unexpected |
| `koi_period` | Float | days | Orbital period — time between consecutive transit midpoints. | `0` missing / `0` invalid (`min=0.242`, `median=9.753`, `max=129,995.8`) |
| `koi_time0bk` | Float | BKJD (`BJD - 2454833.0`) | Transit epoch — timestamp of the first observed transit midpoint in Barycentric Kepler Julian Date. | `0` missing / `0` invalid (`min=120.52`, `median=137.22`, `max=1,472.52`) |
| `koi_duration` | Float | hours | Duration of the transit from first contact to fourth contact. | `0` missing / `0` invalid (`min=0.052`, `median=3.793`, `max=138.54`) |
| `koi_depth` | Float | ppm (parts per million) | Fractional decrease in stellar brightness at mid-transit (10,000 ppm = 1% dip). | `363` missing (`3.80%`) + `1` zero value (`364` total invalid) |

**Complete & physically valid rows (all 7 fields present and valid):**
- `FALSE POSITIVE`: **`4,582`** (of `4,839`)
- `CONFIRMED`: **`2,746`** (of `2,748`)
- `CANDIDATE`: **`1,872`** (of `1,977`)
- **Total:** **`9,200`** (of `9,564`)

*(The `364` rows with missing or zero `koi_depth` are preserved untouched in `data/raw/koi_catalog.csv` and will be explicitly handled during Phase 4 preprocessing.)*

---

## 6. Exploratory Visualizations

Generated directly from `data/raw/koi_catalog.csv` by `scripts/explore_koi_dataset.py`:

- [class_distribution.png](dataset_analysis/class_distribution.png) — Count and percentage of `CONFIRMED`, `CANDIDATE`, and `FALSE POSITIVE` KOIs.
- [orbital_period_distribution.png](dataset_analysis/orbital_period_distribution.png) — Log-scale orbital period distribution (days). Notice the excess of false positives at very short periods (~1 day, eclipsing binaries) and near ~372 days (Kepler's orbital year instrumental artifacts).
- [transit_depth_distribution.png](dataset_analysis/transit_depth_distribution.png) — Log-scale transit depth distribution (ppm). False positives extend to much deeper dips (`>10,000 ppm`), characteristic of stellar eclipses rather than planetary transits.
- [transit_duration_distribution.png](dataset_analysis/transit_duration_distribution.png) — Transit duration distribution (0–99th percentile cutoff at `30.05` hours).

---

## 7. Known Dataset Limitations

1. **Class imbalance:** `FALSE POSITIVE` (`50.60%`) outnumbers `CONFIRMED` (`28.73%`) nearly 1.8 to 1. Accuracy alone is therefore misleading; precision, recall, F1-score, confusion matrix, and ROC/AUC must be used in evaluation.
2. **Missing/invalid depth values:** `363` records have missing `koi_depth` and `1` record has `koi_depth = 0`, which must be documented and handled cleanly before modeling.
3. **Catalogue values vs. light-curve availability:** Having a row in the KOI catalogue does **not** guarantee that all Kepler quarters of light-curve data download cleanly or are free of gaps, cosmic rays, and systematic trends.
4. **Extreme parameter outliers:** A small tail of records have extreme orbital periods (up to `129,995.8` days, often poorly constrained single-event fits) or very long durations (up to `138.54` hours).
5. **Evolving astrophysical labels:** `CANDIDATE` dispositions are provisional and can change with future follow-up missions or analyses.
6. **Selection and mission bias:** Kepler primarily observed a specific field of bright, solar-like stars and is far more sensitive to large, short-period planets than small, long-period Earth analogs.
7. **Multi-planet / overlapping signals:** Because `938` stars host multiple KOIs, one star's light curve may contain transits from multiple planets or mixed signals (e.g., a planet and a false-positive artifact), requiring careful transit-centered extraction using `koi_period` and `koi_time0bk`.

---

## 8. Reproducing Phase 2 Verification

From inside `C:\PROJECTS\NASA\EXOPLANET-DETECTION`:

```powershell
# Download official catalogue (skips safely if a valid file already exists)
.\.venv\Scripts\python.exe scripts\download_koi_catalog.py

# Verify schema, missing values, duplicates, IDs, and physical parameter bounds
.\.venv\Scripts\python.exe scripts\verify_koi_dataset.py

# Regenerate exploratory charts under docs/dataset_analysis/
.\.venv\Scripts\python.exe scripts\explore_koi_dataset.py
```

Machine-readable outputs:
- `data/metadata/koi_download_info.json` — Download source URL, timestamp, HTTP status, and file size.
- `data/metadata/koi_dataset_report.json` — Full verification metrics and PASS/WARNING/FAIL status.
