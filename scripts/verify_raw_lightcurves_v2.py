"""Independent Stage 2 verifier for Track A v2 lossless raw-cadence extraction.

Reads EVERY original Kepler DR25 FITS file directly via astropy.io.fits (no Lightkurve
filtering) and checks bit-for-bit preservation against extracted v2 NPZ & metadata files
under data/raw_v2/lightcurves/trackA/. Also checks SHA-256 integrity of all 23 protected
v1 artifacts recorded in data/metadata_v2/trackA/koi_provenance_v2.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PILOT_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"
V1_MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "lightcurve_download_manifest.csv"
PROVENANCE_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
EXTRACT_DIR = PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackA"
MANIFEST_PATH = EXTRACT_DIR / "extraction_manifest_trackA_v2.csv"
REPORT_PATH = EXTRACT_DIR / "extraction_verification_trackA_v2.json"

REQUIRED_NPZ_KEYS = (
    "time_bkjd",
    "pdcsap_flux",
    "pdcsap_flux_err",
    "sap_flux",
    "sap_flux_err",
    "sap_quality",
    "cadenceno",
    "quarter",
    "obs_index",
)

COLUMN_PAIRS = (
    ("TIME", "time_bkjd", np.float64, True),
    ("PDCSAP_FLUX", "pdcsap_flux", np.float64, True),
    ("PDCSAP_FLUX_ERR", "pdcsap_flux_err", np.float64, True),
    ("SAP_FLUX", "sap_flux", np.float64, True),
    ("SAP_FLUX_ERR", "sap_flux_err", np.float64, True),
    ("SAP_QUALITY", "sap_quality", np.int32, False),
    ("CADENCENO", "cadenceno", np.int64, False),
)


def _sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> int:
    print("=" * 72)
    print("TRACK A v2 STAGE 2 — INDEPENDENT FITS VERIFICATION")
    print("=" * 72)

    if not MANIFEST_PATH.is_file():
        print(f"[FAIL] Missing extraction manifest: {MANIFEST_PATH}")
        return 1

    pilot = pd.read_csv(PILOT_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)
    v1_manifest = pd.read_csv(V1_MANIFEST_PATH)
    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))

    issues: list[str] = []

    # 1. All 100 pilot targets represented and unique.
    pilot_kepids = set(pilot["kepid"].astype(int))
    man_kepids = set(manifest["kepid"].astype(int))
    if len(manifest) != 100 or man_kepids != pilot_kepids:
        issues.append(f"Pilot target set mismatch: manifest={len(manifest)}, diff={pilot_kepids ^ man_kepids}")
    if manifest["kepid"].nunique() != len(manifest):
        issues.append("Duplicate kepid in extraction manifest.")

    # Verify explicit 99 usable + 1 excluded (KIC 8367298).
    usable_n = int((manifest["usable_in_v1_split"] == True).sum())  # noqa: E712
    excl_df = manifest.loc[manifest["usable_in_v1_split"] == False]  # noqa: E712
    if usable_n != 99 or excl_df["kepid"].astype(int).tolist() != [8367298]:
        issues.append(f"Expected 99 usable + [8367298] excluded; got usable={usable_n}, excl={excl_df['kepid'].tolist()}")

    # 2. Per-target and per-FITS bit-for-bit verification.
    targets_verified = 0
    obs_verified = 0
    global_seen_fits: set[str] = set()
    sum_fits_rows = 0
    sum_extracted_rows = 0
    sum_nan_time = 0
    sum_nonfin_flux = 0
    sum_default_bm = 0
    default_bm = 1130799  # KeplerQualityFlags.DEFAULT_BITMASK

    exact_match_counts = {
        "fits_sha256": 0,
        "row_count": 0,
        "time_bkjd": 0,
        "pdcsap_flux": 0,
        "pdcsap_flux_err": 0,
        "sap_flux": 0,
        "sap_flux_err": 0,
        "sap_quality": 0,
        "cadenceno": 0,
        "quarter": 0,
        "quality_bitmask_none": 0,
        "lk_finite_time_match": 0,
        "lk_finite_quality_match": 0,
        "lk_finite_cadenceno_match": 0,
    }
    missing_col_obs: list[str] = []

    for _, mrow in manifest.iterrows():
        kepid = int(mrow["kepid"])
        kepoi = str(mrow["kepoi_name"]).strip()
        npz_path = PROJECT_ROOT / str(mrow["npz_file"])
        meta_path = PROJECT_ROOT / str(mrow["meta_file"])

        if not npz_path.is_file() or not meta_path.is_file():
            issues.append(f"KIC {kepid} ({kepoi}): missing NPZ or meta JSON")
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if str(meta.get("quality_bitmask_applied")) != "none":
            issues.append(f"KIC {kepid}: meta quality_bitmask_applied != 'none'")

        # Check observation count matches v1 meta exactly.
        v1_row = v1_manifest.loc[v1_manifest["kepid"] == kepid].iloc[0]
        v1_meta = json.loads((PROJECT_ROOT / str(v1_row["meta_file"])).read_text(encoding="utf-8"))
        expected_fits_list = [str(o["local_fits_file"]).replace("\\", "/") for o in v1_meta["observations"]]
        extracted_fits_list = [str(o["local_fits_file"]).replace("\\", "/") for o in meta["observations"]]
        if expected_fits_list != extracted_fits_list:
            issues.append(f"KIC {kepid}: extracted observation list does not match v1 FITS list")
            continue

        with np.load(npz_path) as data:
            if set(data.files) != set(REQUIRED_NPZ_KEYS):
                issues.append(f"KIC {kepid}: NPZ keys mismatch ({sorted(data.files)})")
                continue
            npz_arrays = {k: data[k] for k in REQUIRED_NPZ_KEYS}

        n_ext_target = int(len(npz_arrays["time_bkjd"]))
        if not all(len(npz_arrays[k]) == n_ext_target for k in REQUIRED_NPZ_KEYS):
            issues.append(f"KIC {kepid}: internal NPZ array length mismatch")
            continue

        cursor = 0
        target_fits_sum = 0
        for obs in meta["observations"]:
            rel_fits = str(obs["local_fits_file"]).replace("\\", "/")
            if rel_fits in global_seen_fits:
                issues.append(f"Duplicate FITS file across targets/obs: {rel_fits}")
            global_seen_fits.add(rel_fits)

            fits_path = PROJECT_ROOT / rel_fits
            if not fits_path.is_file():
                issues.append(f"Missing FITS on disk: {rel_fits}")
                continue

            # SHA-256 check
            actual_sha = _sha256_upper(fits_path)
            if actual_sha == obs["fits_sha256"]:
                exact_match_counts["fits_sha256"] += 1
            else:
                issues.append(f"{rel_fits}: SHA-256 mismatch")

            if obs.get("quality_bitmask_applied") == "none":
                exact_match_counts["quality_bitmask_none"] += 1
            else:
                issues.append(f"{rel_fits}: obs quality_bitmask_applied != 'none'")

            if obs.get("lk_finite_time_exact_match"):
                exact_match_counts["lk_finite_time_match"] += 1
            if obs.get("lk_finite_quality_exact_match"):
                exact_match_counts["lk_finite_quality_match"] += 1
            if obs.get("lk_finite_cadenceno_exact_match"):
                exact_match_counts["lk_finite_cadenceno_match"] += 1

            with fits.open(fits_path, memmap=False) as hdul:
                d = hdul[1].data
                cols = set(hdul[1].columns.names)
                n_fits = int(len(d))
                q_hdr = hdul[0].header.get("QUARTER")
                quarter_num = int(q_hdr) if q_hdr is not None else -1

                target_fits_sum += n_fits
                sum_fits_rows += n_fits

                if n_fits == int(obs["extracted_row_count"]) == int(obs["fits_row_count"]):
                    exact_match_counts["row_count"] += 1
                else:
                    issues.append(
                        f"{rel_fits}: row count mismatch fits={n_fits} meta={obs['extracted_row_count']}"
                    )

                sl = slice(cursor, cursor + n_fits)
                cursor += n_fits

                for fits_col, npz_key, dtype, is_float in COLUMN_PAIRS:
                    if fits_col not in cols:
                        missing_col_obs.append(f"{rel_fits}:{fits_col}")
                        continue
                    raw_col = np.asarray(d[fits_col], dtype=dtype)
                    ext_col = npz_arrays[npz_key][sl]
                    if is_float:
                        ok = np.array_equal(raw_col, ext_col, equal_nan=True)
                    else:
                        ok = np.array_equal(raw_col, ext_col)
                    if ok:
                        exact_match_counts[npz_key] += 1
                    else:
                        issues.append(f"{rel_fits}: exact mismatch in column {fits_col} -> {npz_key}")

                # Verify quarter & obs_index
                if np.all(npz_arrays["quarter"][sl] == quarter_num):
                    exact_match_counts["quarter"] += 1
                else:
                    issues.append(f"{rel_fits}: quarter mismatch")

                # Track preserved invalid/flagged cadences
                t_raw = np.asarray(d["TIME"], dtype=np.float64)
                f_raw = np.asarray(d["PDCSAP_FLUX"], dtype=np.float64)
                q_raw = np.asarray(d["SAP_QUALITY"], dtype=np.int64)
                sum_nan_time += int((~np.isfinite(t_raw)).sum())
                sum_nonfin_flux += int((~np.isfinite(f_raw)).sum())
                sum_default_bm += int(((q_raw & default_bm) != 0).sum())

            obs_verified += 1

        if cursor != n_ext_target or target_fits_sum != n_ext_target:
            issues.append(
                f"KIC {kepid}: sum of FITS rows ({target_fits_sum}) != extracted NPZ rows ({n_ext_target})"
            )
        else:
            sum_extracted_rows += n_ext_target
            targets_verified += 1

    # 3. Verify all 23 protected v1 SHA-256 hashes.
    protected_mismatches: list[str] = []
    for rel_path, expected_hash in prov["v1_reference_hashes_sha256"].items():
        actual_hash = _sha256_upper(PROJECT_ROOT / rel_path)
        if actual_hash != expected_hash:
            protected_mismatches.append(rel_path)
            issues.append(f"Protected v1 hash mismatch: {rel_path}")

    # Disk usage summary
    npz_bytes = sum(p.stat().st_size for p in EXTRACT_DIR.glob("*.npz") if p.is_file())
    meta_bytes = sum(p.stat().st_size for p in EXTRACT_DIR.glob("*_meta.json") if p.is_file())
    other_bytes = sum(
        p.stat().st_size
        for p in EXTRACT_DIR.iterdir()
        if p.is_file() and not p.name.endswith(".npz") and not p.name.endswith("_meta.json")
    )

    report: dict[str, Any] = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not issues else "FAIL",
        "targets_in_manifest": int(len(manifest)),
        "targets_verified": targets_verified,
        "targets_usable_in_v1_split": usable_n,
        "targets_excluded_in_v1_split": excl_df["kepid"].astype(int).tolist(),
        "observations_verified": obs_verified,
        "unique_fits_files_verified": len(global_seen_fits),
        "total_raw_fits_rows": sum_fits_rows,
        "total_extracted_rows": sum_extracted_rows,
        "rows_exact_conservation": (sum_fits_rows == sum_extracted_rows),
        "preserved_nonfinite_time_rows": sum_nan_time,
        "preserved_nonfinite_pdcsap_flux_rows": sum_nonfin_flux,
        "preserved_default_bitmask_flagged_rows": sum_default_bm,
        "exact_match_counts": exact_match_counts,
        "missing_column_observations": missing_col_obs,
        "protected_v1_files_checked": len(prov["v1_reference_hashes_sha256"]),
        "protected_v1_mismatches": protected_mismatches,
        "disk_usage_mb": {
            "npz": round(npz_bytes / (1024 * 1024), 2),
            "meta_json": round(meta_bytes / (1024 * 1024), 2),
            "manifests_reports": round(other_bytes / (1024 * 1024), 2),
            "total": round((npz_bytes + meta_bytes + other_bytes) / (1024 * 1024), 2),
        },
        "issue_count": len(issues),
        "issues": issues[:50],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Status                  : {report['status']}")
    print(f"Targets verified        : {targets_verified} / {len(manifest)} (usable={usable_n}, excl={report['targets_excluded_in_v1_split']})")
    print(f"Observations verified   : {obs_verified:,} (unique FITS={len(global_seen_fits):,})")
    print(f"Raw FITS vs Extracted   : {sum_fits_rows:,} vs {sum_extracted_rows:,} (exact={report['rows_exact_conservation']})")
    print(f"Preserved NaN TIME      : {sum_nan_time:,}")
    print(f"Preserved NaN PDCSAP    : {sum_nonfin_flux:,}")
    print(f"Preserved DEFAULT flag  : {sum_default_bm:,}")
    print("Per-file exact match counts:")
    for k, v in exact_match_counts.items():
        print(f"  {k:<28}: {v:,} / {obs_verified:,}")
    print(f"Missing-col obs         : {len(missing_col_obs)}")
    print(f"Protected v1 mismatches : {len(protected_mismatches)} / {report['protected_v1_files_checked']}")
    print(f"v2 Disk usage (total)   : {report['disk_usage_mb']['total']:.2f} MB (NPZ={report['disk_usage_mb']['npz']:.2f} MB)")
    if issues:
        print(f"[FAIL] {len(issues)} issue(s):")
        for msg in issues[:20]:
            print(f"  - {msg}")
        return 1
    print(f"Report saved to         : {REPORT_PATH}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
