"""Independent offline verifier for Stage B2 Track B DR25 FITS & lossless extraction.

Re-reads EVERY downloaded FITS file directly via astropy.io.fits (zero Lightkurve
filtering) and checks bit-for-bit equality against NPZ archives, metadata sidecars,
B2 ledger transition rules, split inheritance, Track A disjointness, and all
protected catalogue / B1 / v1 SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
EXPECTED_CATALOG_SHA256 = "D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071"

TRACKA_PROV_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
TRACKA_SPLIT_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
TRACKB_META_DIR = PROJECT_ROOT / "data" / "metadata_v2" / "trackB"
B2_LEDGER_PATH = TRACKB_META_DIR / "trackB_selection_ledger_b2.csv"
TRACKB_SPLIT_PATH = TRACKB_META_DIR / "trackB_split_reference_v2.json"

OUT_ROOT = PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackB"
FITS_ROOT = OUT_ROOT / "fits"
NPZ_ROOT = OUT_ROOT / "npz"
META_ROOT = OUT_ROOT / "meta"
REPORT_PATH = OUT_ROOT / "reports" / "acquisition_verification_trackB_v2.json"

EXPECTED_B1_HASHES = {
    "selection_queue_v2.csv": "6E3265ECF05DFE4688DC72D97A8192EE74ED35594F0BA04085499E2C1542C7CD",
    "trackB_selection_ledger.csv": "0BA75AC94E520A33238F92A3C6B436AD1E61E6604068F218B3500320768DCD13",
    "trackB_split_reference_v2.json": "9787315C66962E2837B841A4954F2B36BA735C85C6ABBC03D8772A64F666E66B",
    "trackB_cohort_balance_v2.json": "A78AC251F7ACBE6C1074F94A75B47B1F4CF64E41BEE3F047495D604F84FCAD35",
    "trackB_selection_manifest_v2.json": "66662E1ED4BD7EF38064586B59452CB4764D12323A24BD7396311AE7A0E4C06A",
}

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

ALLOWED_ROLES = {"primary", "backup", "backup_replacement", "unused_backup"}
ALLOWED_STATUS = {"pending_acquisition", "unused_backup", "included", "excluded_failed", "unused"}


def _sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _period_bin(p: float) -> str:
    if p < 10.0:
        return "<10"
    if p <= 100.0:
        return "10-100"
    if p <= 365.0:
        return "100-365"
    return ">365"


def main() -> int:
    print("=" * 72)
    print("STAGE B2 — INDEPENDENT TRACK B FITS & EXTRACTION VERIFIER")
    print("=" * 72)

    if not B2_LEDGER_PATH.is_file():
        print(f"[FAIL] Missing B2 ledger: {B2_LEDGER_PATH}")
        return 1

    ledger = pd.read_csv(B2_LEDGER_PATH)
    issues: list[str] = []

    # Enum checks (protocol v2.0.1)
    bad_roles = set(ledger["queue_role"].astype(str).unique()) - ALLOWED_ROLES
    bad_status = set(ledger["final_inclusion_status"].astype(str).unique()) - ALLOWED_STATUS
    if bad_roles:
        issues.append(f"Invalid queue_role values: {bad_roles}")
    if bad_status:
        issues.append(f"Invalid final_inclusion_status values: {bad_status}")

    inc = ledger.loc[ledger["final_inclusion_status"] == "included"].copy()
    failed = ledger.loc[ledger["final_inclusion_status"] == "excluded_failed"].copy()
    if len(inc) != 300:
        issues.append(f"Expected 300 included stars, found {len(inc)}")
    if inc["kepid"].nunique() != len(inc):
        issues.append("Duplicate kepid among included stars!")
    for cls in ("CONFIRMED", "FALSE POSITIVE"):
        n_c = int((inc["koi_disposition"] == cls).sum())
        if n_c != 150:
            issues.append(f"Expected 150 included {cls}, found {n_c}")

    # Track A disjointness
    ta = json.loads(TRACKA_SPLIT_PATH.read_text(encoding="utf-8"))
    ta_ids = set(ta["train_kepids"]) | set(ta["val_kepids"]) | set(ta["test_kepids"]) | {int(e["kepid"]) for e in ta["excluded"]}
    if not set(inc["kepid"].astype(int)).isdisjoint(ta_ids):
        issues.append("Track B included stars overlap Track A!")

    # Split inheritance check
    tb_sp = json.loads(TRACKB_SPLIT_PATH.read_text(encoding="utf-8"))
    orig_sp_map: dict[int, str] = {}
    for k in tb_sp["train_kepids"]:
        orig_sp_map[int(k)] = "train"
    for k in tb_sp["val_kepids"]:
        orig_sp_map[int(k)] = "val"
    for k in tb_sp["test_kepids"]:
        orig_sp_map[int(k)] = "test"
    for _, row in inc.iterrows():
        okid = int(row["original_kepid"])
        if orig_sp_map.get(okid) != str(row["inherited_split"]):
            issues.append(f"Split inheritance mismatch for kepid={row['kepid']} (orig={okid})")

    # Per-FITS bit-for-bit verification
    seen_fits: set[str] = set()
    targets_verified = 0
    obs_verified = 0
    sum_fits_rows = 0
    sum_ext_rows = 0
    sum_nan_t = 0
    sum_nonfin_pf = 0
    sum_def_bm = 0
    default_bm = 1130799
    exact = {
        "fits_sha256": 0, "kepid_header": 0, "data_rel_25": 0, "obsmode_llc": 0,
        "quarter": 0, "row_count": 0, "time_bkjd": 0, "pdcsap_flux": 0,
        "pdcsap_flux_err": 0, "sap_flux": 0, "sap_flux_err": 0,
        "sap_quality": 0, "cadenceno": 0, "quality_bitmask_none": 0,
        "lk_finite_time_match": 0, "lk_finite_quality_match": 0, "lk_finite_cadenceno_match": 0,
    }

    for _, row in inc.iterrows():
        kepid = int(row["kepid"])
        npz_path = PROJECT_ROOT / str(row["npz_file"])
        meta_path = PROJECT_ROOT / str(row["meta_file"])
        if not npz_path.is_file() or not meta_path.is_file():
            issues.append(f"KIC {kepid}: missing NPZ or meta JSON")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("quality_bitmask_applied") != "none":
            issues.append(f"KIC {kepid}: quality_bitmask_applied != 'none'")

        with np.load(npz_path) as data:
            if set(data.files) != set(REQUIRED_NPZ_KEYS):
                issues.append(f"KIC {kepid}: NPZ key mismatch")
                continue
            npz_arrs = {k: data[k] for k in REQUIRED_NPZ_KEYS}

        n_ext = int(len(npz_arrs["time_bkjd"]))
        if not all(len(npz_arrs[k]) == n_ext for k in REQUIRED_NPZ_KEYS):
            issues.append(f"KIC {kepid}: internal NPZ array length mismatch")
            continue

        cursor = 0
        t_fits_sum = 0
        for obs in meta["observations"]:
            rel_fits = str(obs["local_fits_file"]).replace("\\", "/")
            if rel_fits in seen_fits:
                issues.append(f"Duplicate FITS file: {rel_fits}")
            seen_fits.add(rel_fits)
            fp = PROJECT_ROOT / rel_fits
            if not fp.is_file():
                issues.append(f"Missing FITS: {rel_fits}")
                continue
            if _sha256_upper(fp) == obs["fits_sha256"]:
                exact["fits_sha256"] += 1
            else:
                issues.append(f"{rel_fits}: SHA-256 mismatch")

            if obs.get("quality_bitmask_applied") == "none":
                exact["quality_bitmask_none"] += 1
            if obs.get("lk_finite_time_exact_match"):
                exact["lk_finite_time_match"] += 1
            if obs.get("lk_finite_quality_exact_match"):
                exact["lk_finite_quality_match"] += 1
            if obs.get("lk_finite_cadenceno_exact_match"):
                exact["lk_finite_cadenceno_match"] += 1

            with fits.open(fp, memmap=False) as hdul:
                ph = hdul[0].header
                d = hdul[1].data
                n_f = int(len(d))
                t_fits_sum += n_f
                sum_fits_rows += n_f

                if int(ph.get("KEPLERID", -1)) == kepid:
                    exact["kepid_header"] += 1
                else:
                    issues.append(f"{rel_fits}: KEPLERID mismatch")
                if int(ph.get("DATA_REL", -1)) == 25:
                    exact["data_rel_25"] += 1
                else:
                    issues.append(f"{rel_fits}: DATA_REL != 25")
                if str(ph.get("OBSMODE", "")).strip().lower() == "long cadence":
                    exact["obsmode_llc"] += 1
                else:
                    issues.append(f"{rel_fits}: OBSMODE != long cadence")

                q_num = int(ph.get("QUARTER", -1))
                if n_f == int(obs["extracted_row_count"]):
                    exact["row_count"] += 1
                else:
                    issues.append(f"{rel_fits}: row count mismatch")

                sl = slice(cursor, cursor + n_f)
                cursor += n_f
                if np.all(npz_arrs["quarter"][sl] == q_num):
                    exact["quarter"] += 1
                else:
                    issues.append(f"{rel_fits}: quarter mismatch")

                for fc, nk, dt, is_fl in COLUMN_PAIRS:
                    raw_c = np.asarray(d[fc], dtype=dt)
                    ext_c = npz_arrs[nk][sl]
                    ok = np.array_equal(raw_c, ext_c, equal_nan=True) if is_fl else np.array_equal(raw_c, ext_c)
                    if ok:
                        exact[nk] += 1
                    else:
                        issues.append(f"{rel_fits}: mismatch in {fc}")

                tr = np.asarray(d["TIME"], dtype=np.float64)
                fr = np.asarray(d["PDCSAP_FLUX"], dtype=np.float64)
                qr = np.asarray(d["SAP_QUALITY"], dtype=np.int64)
                sum_nan_t += int((~np.isfinite(tr)).sum())
                sum_nonfin_pf += int((~np.isfinite(fr)).sum())
                sum_def_bm += int(((qr & default_bm) != 0).sum())
            obs_verified += 1

        if cursor != n_ext or t_fits_sum != n_ext:
            issues.append(f"KIC {kepid}: row sum mismatch ({t_fits_sum} != {n_ext})")
        else:
            sum_ext_rows += n_ext
            targets_verified += 1

    # Attrition breakdown by class, period bin, and multiplicity
    attrition: list[dict[str, Any]] = []
    for _, fr in failed.iterrows():
        attrition.append(
            {
                "kepid": int(fr["kepid"]),
                "representative_kepoi": str(fr["representative_kepoi"]),
                "class": str(fr["koi_disposition"]),
                "period_bin": _period_bin(float(fr["koi_period_days"])),
                "multiplicity": int(fr["multiplicity_full_catalog"]),
                "queue_role": str(fr["queue_role"]),
                "failure_stage": str(fr["failure_stage"]),
                "failure_reason": str(fr["failure_reason"]),
            }
        )

    # Protected hash verification
    cat_ok = _sha256_upper(CATALOG_PATH) == EXPECTED_CATALOG_SHA256
    if not cat_ok:
        issues.append("Catalogue SHA-256 mismatch!")
    b1_mm = [fn for fn, exp in EXPECTED_B1_HASHES.items() if _sha256_upper(TRACKB_META_DIR / fn) != exp]
    if b1_mm:
        issues.append(f"B1 hash mismatches: {b1_mm}")
    prov = json.loads(TRACKA_PROV_PATH.read_text(encoding="utf-8"))
    v1_mm = [rel for rel, exp in prov["v1_reference_hashes_sha256"].items() if _sha256_upper(PROJECT_ROOT / rel) != exp]
    if v1_mm:
        issues.append(f"Protected v1 hash mismatches: {v1_mm}")

    fits_bytes = sum(p.stat().st_size for p in FITS_ROOT.rglob("*.fits") if p.is_file())
    npz_bytes = sum(p.stat().st_size for p in NPZ_ROOT.glob("*.npz") if p.is_file())
    meta_bytes = sum(p.stat().st_size for p in META_ROOT.glob("*_meta.json") if p.is_file())

    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not issues else "FAIL",
        "targets_included": int(len(inc)),
        "targets_verified": targets_verified,
        "targets_failed_attempts": int(len(failed)),
        "backup_replacements": int((inc["queue_role"] == "backup_replacement").sum()),
        "observations_verified": obs_verified,
        "unique_fits_files": len(seen_fits),
        "total_raw_fits_rows": sum_fits_rows,
        "total_extracted_rows": sum_ext_rows,
        "rows_exact_conservation": (sum_fits_rows == sum_ext_rows),
        "preserved_nonfinite_time_rows": sum_nan_t,
        "preserved_nonfinite_pdcsap_flux_rows": sum_nonfin_pf,
        "preserved_default_bitmask_flagged_rows": sum_def_bm,
        "exact_match_counts": exact,
        "attrition_records": attrition,
        "disk_usage_mb": {
            "fits": round(fits_bytes / (1024 * 1024), 2),
            "npz": round(npz_bytes / (1024 * 1024), 2),
            "meta_json": round(meta_bytes / (1024 * 1024), 2),
            "total": round((fits_bytes + npz_bytes + meta_bytes) / (1024 * 1024), 2),
        },
        "catalogue_sha256_ok": cat_ok,
        "b1_hash_mismatches": b1_mm,
        "protected_v1_mismatches": v1_mm,
        "issue_count": len(issues),
        "issues": issues[:50],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Status                : {report['status']}")
    print(f"Targets verified      : {targets_verified} / {len(inc)} (repl={report['backup_replacements']}, failed={len(failed)})")
    print(f"Observations verified : {obs_verified:,} (unique FITS={len(seen_fits):,})")
    print(f"Raw FITS vs Extracted : {sum_fits_rows:,} vs {sum_ext_rows:,} (exact={report['rows_exact_conservation']})")
    print(f"NaN TIME / NaN PDCSAP : {sum_nan_t:,} / {sum_nonfin_pf:,} | DEFAULT flag: {sum_def_bm:,}")
    print(f"Disk (FITS+NPZ+meta)  : {report['disk_usage_mb']['fits']:.1f} + {report['disk_usage_mb']['npz']:.1f} + {report['disk_usage_mb']['meta_json']:.1f} = {report['disk_usage_mb']['total']:.1f} MB")
    print(f"Hashes (cat/B1/v1)    : cat={cat_ok}, B1_mm={len(b1_mm)}, v1_mm={len(v1_mm)}")
    if issues:
        for msg in issues[:20]:
            print(f"  [ISSUE] {msg}")
        return 1
    print(f"Report saved to       : {REPORT_PATH}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
