# ExoSight — Track B Protocol Amendment `v2.0.1`

| Field | Value |
| :--- | :--- |
| **Project** | ExoSight (`C:\PROJECTS\NASA\EXOPLANET-DETECTION`) |
| **Previous Protocol** | `ExoSight-TrackB-v2.0-FROZEN` (Stage 5.2) |
| **Amended Protocol** | **`ExoSight-TrackB-v2.0.1`** |
| **Amendment Date (UTC)** | `2026-12-27` |
| **Audit Reference** | Stage B1.1 Independent Artifact Audit (`PASS WITH WARNINGS`) |
| **Scope of Change** | **Documentation-only amendment.** Zero data, target, queue, split, code, or hash modifications. |

---

## 1. Purpose of This Amendment

During the Stage B1.1 independent read-only audit of Stage B1 outputs, two minor documentation/schema clarifications were identified:

1. **Pre-acquisition ledger status enums:** `trackB_selection_ledger.csv` used pre-download state labels (`queue_role = "backup"` and `final_inclusion_status = "pending_acquisition" | "unused_backup"`) that were semantically clearer than marking untouched primary targets `included` or `unused`, but deviated from the literal enum wording written in Stage 5.2.
2. **Ultra-short-period window-regime label:** Five `FALSE POSITIVE` backup rows had `4 × T_dur < 0.20 days` **and** `0.48 × P < 0.20 days`, causing `classify_window_regime()` to label them `"other"` instead of explicitly naming the active constraint (`period_cap_overrides_floor`).

This amendment formally records those definitions and locks the rules governing Stage B2 **without** modifying any Stage B1 artifact.

---

## 2. Formal Ledger Schema Amendment

### 2.1 `queue_role` (Amended Allowed Values)

| Value | Meaning |
| :--- | :--- |
| `primary` | Star in ranks `1–150` of its class's initial deterministic draw (`300` total). |
| `backup` | Star in ranks `151+` of its class's precomputed queue prior to any replacement event (`5,872` total at B1). |
| `backup_replacement` | Backup star promoted in Stage B2+ to replace a failed primary (or previously failed replacement) target from the **same class**. |
| `unused_backup` | Backup star never promoted after cohort completion or termination. |

### 2.2 `final_inclusion_status` (Amended Allowed Values)

| Value | Meaning |
| :--- | :--- |
| `pending_acquisition` | Initial B1 state for all `300` `primary` targets prior to download and validation. |
| `unused_backup` | Initial B1 state for all `5,872` untouched `backup` targets (and final state for unpromoted backups). |
| `included` | Target has passed **both** acquisition/raw-FITS verification **and** required Stage B3 preprocessing acceptance checks (at least 1 usable transit window). **Never** assign `included` merely because files downloaded. |
| `excluded_failed` | Target failed discovery, download, FITS parsing, cleaning, or window extraction. |
| `unused` | Reserved for any non-promoted or retired record outside active inclusion/failure tracking. |

---

## 3. Ledger Transition & Audit-Trail Rules (Stage B2+)

1. **Immutable B1 ledger:** `data/metadata_v2/trackB/trackB_selection_ledger.csv` remains **permanently read-only**. Stage B2 must write a **new** ledger file (e.g., `trackB_selection_ledger_b2.csv`).
2. **Permitted state transitions:**
   - Primary (`queue_role = primary`, `final_inclusion_status = pending_acquisition`) → `included` *(only after passing acquisition + preprocessing checks)* **or** `excluded_failed`.
   - Backup (`queue_role = backup`, `final_inclusion_status = unused_backup`) → promoted to `queue_role = backup_replacement` (`pending_acquisition` → `included` or `excluded_failed`), **or** remains `unused_backup`.
   - Terminal states (`included`, `excluded_failed`) may not revert without a formal versioned protocol amendment.
3. **Mandatory replacement linkage:** Every `backup_replacement` row must populate `replaced_kepid` (and preserve `original_kepid`) linking directly to the exact failed KIC it replaces.
4. **Mandatory failure documentation:** Every `excluded_failed` row must record an explicit `failure_stage` (`discovery` | `download` | `parse` | `cleaning` | `window_extraction`) and non-empty `failure_reason`.
5. **Class balance:** Final target cohort remains **`150` `CONFIRMED`-only** and **`150` `FALSE POSITIVE`-only** (`300` usable stars), drawing replacements strictly from the **same-class** precomputed backup queue in ascending `draw_rank` order.
6. **Prohibited replacements:** Zero silent replacements. Zero replacements based on CNN/LogReg scores, validation/test metrics, or perceived classification difficulty.
7. **Complete audit trail:** Retain every attempted, failed, replaced, and unused row in `trackB_selection_ledger_b2.csv`, and report attrition stratified by class, period bin (`<10`, `10–100`, `100–365`, `>365` days), and multiplicity.

---

## 4. Geometry Window-Regime Clarification

Add the explicit label:

- **`period_cap_overrides_floor`** — applies when **both**:
  - $4 \times T_{\text{dur}} < 0.20\text{ days}$, **and**
  - $0.48 \times P < 0.20\text{ days}$

Under `min(max(4 × T_dur, 0.20), 0.48 × P)`, the `0.48 × P` cap overrides the `0.20 d` floor.

**Affected rows in the immutable Stage B1 queue (`5` `FALSE POSITIVE` backup rows; `0` in primary `300`):**

| `kepid` | `representative_kepoi` | `koi_period_days` | `koi_duration_hours` | `hw_days` | B1 Queue Label | Clarified Meaning |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `3233043` | `K00966.01` | `0.379463865` | `0.86896` | `0.18214266` | `other` | `period_cap_overrides_floor` |
| `9153554` | `K03044.01` | `0.373684977` | `0.96210` | `0.17936879` | `other` | `period_cap_overrides_floor` |
| `12170648` | `K02875.01` | `0.299697755` | `0.84730` | `0.14385492` | `other` | `period_cap_overrides_floor` |
| `10527135` | `K02622.01` | `0.328686504` | `0.85920` | `0.15776952` | `other` | `period_cap_overrides_floor` |
| `7269881` | `K02916.01` | `0.306937807` | `0.59250` | `0.14733015` | `other` | `period_cap_overrides_floor` |

`R1` ranking is unaffected (all 5 rank below `uncapped_4x_tdur`). The existing B1 queue CSV is **not** modified; if any of these 5 stars is later promoted in Stage B2, Stage B2 metadata must record `window_regime = "period_cap_overrides_floor"`.

---

## 5. Unchanged Scientific Design (Frozen from `v2.0-FROZEN`)

- **Eligible pools:** `1,879` `CONFIRMED`-only + `4,293` `FALSE POSITIVE`-only = `6,172` pure, Track-A-disjoint, geometry-feasible unique `kepid` stars (`30.44%` `CONFIRMED` prevalence).
- **Selected cohort:** `300` primary stars (`150` per class), target-uniform PCG64 draw (`star_seed = 2026`), `5,872` backup stars.
- **Representative-KOI rule:** Frozen **`R1`** (`uncapped_4x_tdur` regime first, tie-break lexicographically smallest `kepoi_name`).
- **Frozen split:** `210` train (`105C/105FP`) / `45` val (`22C/23FP`) / `45` test (`23C/22FP`), `kepid`-grouped (`split_seed_stage1 = 2026`, `split_seed_stage2 = 2027`), zero overlaps internally or with Track A.
- **Pre-registered comparisons:** `default_policyA` (control), `default_policyB` (primary), `hard_policyB` (exploratory); `ExoplanetCNN1D` (5 seeds: `42, 123, 2024, 3407, 7777`) vs. deterministic 28-feature `LogReg`; fixed threshold `0.50`; target-level primary / window-level secondary; `ch0`-only vs. `ch0+ch1` ablation; cluster-bootstrap CIs; Brier score, log-loss, reliability diagram & ECE (with small-sample caveat); prevalence-adjusted `PPV`/`NPV` at `30.44%`.
- **Label provenance:** Cumulative `koi_disposition` — status **`unverified_cumulative_vs_dr25`** unchanged.

---

## 6. Frozen Split Limitation (Preserved — Do Not Reshuffle)

- All **`4`** selected multi-KOI `FALSE POSITIVE` stars (`4150611`, `5816811`, `6307521`, `7755741`) reside in **`train`**.
- Both **`val` (`0`)** and **`test` (`0`)** contain **zero** multi-KOI `FALSE POSITIVE` stars (all `8` multi-KOI test stars are `CONFIRMED`).
- Consequently, the multi-KOI-only test subset **cannot** support binary classification metrics (`ROC-AUC`, `PR-AUC`, specificity are undefined without negatives).
- The pre-registered **`single-KOI`-only test diagnostic** contains **`15` `CONFIRMED`** and **`22` `FALSE POSITIVE`** stars (**`37` total**). It is strictly an **exploratory, small-sample diagnostic** and does not carry formal statistical power claims.
- **The frozen split must NOT be reshuffled.**

---

## 7. Immutable Stage B1 Artifacts (Verified Against Disk on `2026-12-27`)

| File (`data/metadata_v2/trackB/`) | Verified SHA-256 |
| :--- | :--- |
| `selection_queue_v2.csv` | `6E3265ECF05DFE4688DC72D97A8192EE74ED35594F0BA04085499E2C1542C7CD` |
| `trackB_selection_ledger.csv` | `0BA75AC94E520A33238F92A3C6B436AD1E61E6604068F218B3500320768DCD13` |
| `trackB_split_reference_v2.json` | `9787315C66962E2837B841A4954F2B36BA735C85C6ABBC03D8772A64F666E66B` |
| `trackB_cohort_balance_v2.json` | `A78AC251F7ACBE6C1074F94A75B47B1F4CF64E41BEE3F047495D604F84FCAD35` |
| `trackB_selection_manifest_v2.json` | `66662E1ED4BD7EF38064586B59452CB4764D12323A24BD7396311AE7A0E4C06A` |

All **`23 / 23` protected v1 artifacts** recorded in `data/metadata_v2/trackA/koi_provenance_v2.json` (including `data/raw/koi_catalog.csv` = `D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071`) matched identically (`0` mismatches).

---

## 8. Remaining Limitations & Next Gate

- Label alignment remains **`unverified_cumulative_vs_dr25`**.
- Pilot size (`n = 45` test stars; `n = 37` single-KOI diagnostic) remains insufficient for formal power claims.
- Non-random long-period attrition (`9` selected `FP` stars have `P > 365 d`) will be tracked via `trackB_selection_ledger_b2.csv` during Stage B2.
- Model outputs remain experimental screening scores, never independent exoplanet confirmations.
- **Stage B2 (external DR25 FITS downloads) is NOT authorized by this amendment.**
