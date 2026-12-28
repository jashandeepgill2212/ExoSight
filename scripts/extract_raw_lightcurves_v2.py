"""Track A v2 — Stage 2: Lossless raw-cadence extraction from existing v1 FITS files.

Strict preservation & scientific rules:
- Reads existing unmodified Kepler DR25 _llc.fits files under data/raw/lightcurves/fits/.
- Writes ONLY under data/raw_v2/lightcurves/trackA/.
- Never modifies any v1 directory, file, or Stage 1 metadata JSON.
- Zero internet downloads, zero preprocessing, zero quality filtering, zero sorting.
- Extracts ALL raw FITS rows (including TIME=NaN, nonfinite flux, duplicates, and all
  flagged cadences) in original observation/cadence order via astropy.io.fits.
- Also calls lk.read(fits_path, flux_column="pdcsap_flux", quality_bitmask="none") on
  every FITS file to confirm quality_bitmask="none" behavior and explicitly log the
  NaN-TIME rows that Lightkurve drops internally inside read_generic_lightcurve().
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits

warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

import lightkurve as lk  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PILOT_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"
V1_MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "lightcurve_download_manifest.csv"
STAGE1_SPLIT_REF_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackA"

EXPECTED_FITS_COLUMNS = [
    ("TIME", "time_bkjd", np.float64),
    ("PDCSAP_FLUX", "pdcsap_flux", np.float64),
    ("PDCSAP_FLUX_ERR", "pdcsap_flux_err", np.float64),
    ("SAP_FLUX", "sap_flux", np.float64),
    ("SAP_FLUX_ERR", "sap_flux_err", np.float64),
    ("SAP_QUALITY", "sap_quality", np.int32),
    ("CADENCENO", "cadenceno", np.int64),
]


def _sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _load_v1_split_lookup() -> dict[int, str]:
    ref = json.loads(STAGE1_SPLIT_REF_PATH.read_text(encoding="utf-8"))
    lookup: dict[int, str] = {}
    for kid in ref["train_kepids"]:
        lookup[int(kid)] = "train"
    for kid in ref["val_kepids"]:
        lookup[int(kid)] = "val"
    for kid in ref["test_kepids"]:
        lookup[int(kid)] = "test"
    for ex in ref["excluded"]:
        lookup[int(ex["kepid"])] = "excluded_geometry"
    return lookup


def extract_one_target(
    pilot_row: pd.Series,
    v1_manifest_row: pd.Series,
    split_lookup: dict[int, str],
) -> dict[str, Any]:
    kepid = int(pilot_row["kepid"])
    kepoi = str(pilot_row["kepoi_name"]).strip()
    disp = str(pilot_row["koi_disposition"]).strip()
    v1_split = split_lookup.get(kepid, "unknown")
    usable_in_v1_split = v1_split in {"train", "val", "test"}

    stem = f"KIC_{kepid}_{kepoi.replace(' ', '_')}"
    npz_path = OUTPUT_DIR / f"{stem}.npz"
    meta_path = OUTPUT_DIR / f"{stem}_meta.json"

    v1_meta_path = PROJECT_ROOT / str(v1_manifest_row["meta_file"])
    v1_meta = json.loads(v1_meta_path.read_text(encoding="utf-8"))
    observations = v1_meta.get("observations", [])

    warnings_list: list[str] = []
    errors_list: list[str] = []
    obs_records: list[dict[str, Any]] = []

    arrays_by_key: dict[str, list[np.ndarray]] = {
        dst_key: [] for _, dst_key, _ in EXPECTED_FITS_COLUMNS
    }
    arrays_by_key["quarter"] = []
    arrays_by_key["obs_index"] = []

    total_fits_rows = 0
    total_lk_rows = 0
    total_nan_time_rows = 0
    total_nonfinite_pdcsap = 0
    total_default_bm_rows = 0
    default_bitmask_val = int(lk.utils.KeplerQualityFlags.DEFAULT_BITMASK)

    all_missing_cols: set[str] = set()
    all_seen_obs_ids: set[str] = set()

    for obs_local_idx, obs in enumerate(observations):
        rel_fits = str(obs["local_fits_file"]).replace("\\", "/")
        fits_path = PROJECT_ROOT / rel_fits
        obs_id = str(obs.get("obs_id", fits_path.stem)).strip()
        filename = fits_path.name

        if obs_id in all_seen_obs_ids:
            errors_list.append(f"Duplicate observation id encountered: {obs_id}")
            continue
        all_seen_obs_ids.add(obs_id)

        if not fits_path.is_file():
            errors_list.append(f"Missing FITS file: {rel_fits}")
            continue

        fits_sha256 = _sha256_upper(fits_path)
        fits_size_bytes = int(fits_path.stat().st_size)

        # 1. Read raw FITS table losslessly (zero filtering, original row order).
        with fits.open(fits_path, memmap=False) as hdul:
            primary_hdr = hdul[0].header
            tbl_hdr = hdul[1].header
            data = hdul[1].data
            available_cols = [str(c) for c in hdul[1].columns.names]
            n_fits = int(len(data))

            fits_kepid = primary_hdr.get("KEPLERID")
            quarter_val = primary_hdr.get("QUARTER")
            quarter_num = int(quarter_val) if quarter_val is not None else -1
            data_rel = primary_hdr.get("DATA_REL")
            bjdrefi = tbl_hdr.get("BJDREFI")
            bjdreff = tbl_hdr.get("BJDREFF")
            timesys = str(tbl_hdr.get("TIMESYS", "")).strip()

            if fits_kepid is not None and int(fits_kepid) != kepid:
                errors_list.append(
                    f"{filename}: KEPLERID mismatch (FITS={fits_kepid}, expected={kepid})"
                )
                continue

            if bjdrefi != 2454833 or (bjdreff is not None and float(bjdreff) != 0.0):
                warnings_list.append(
                    f"{filename}: unexpected BJDREF (BJDREFI={bjdrefi}, BJDREFF={bjdreff})"
                )

            missing_cols: list[str] = []
            obs_arrays: dict[str, np.ndarray] = {}
            for src_col, dst_key, dtype in EXPECTED_FITS_COLUMNS:
                if src_col in available_cols:
                    obs_arrays[dst_key] = np.asarray(data[src_col], dtype=dtype).copy()
                else:
                    missing_cols.append(src_col)
                    all_missing_cols.add(src_col)
                    fill_val = np.nan if np.issubdtype(dtype, np.floating) else -1
                    obs_arrays[dst_key] = np.full(n_fits, fill_val, dtype=dtype)

        if missing_cols:
            warnings_list.append(f"{filename}: missing expected columns {missing_cols}")

        # 2. Cross-check explicitly with Lightkurve quality_bitmask="none".
        lk_err = ""
        lk_rows = -1
        lk_time_match = False
        lk_quality_match = False
        lk_cadence_match = False
        lk_nan_dropped = -1
        try:
            lc = lk.read(fits_path, flux_column="pdcsap_flux", quality_bitmask="none")
            lk_rows = int(len(lc))
            t_raw = obs_arrays["time_bkjd"]
            fin_t = np.isfinite(t_raw)
            lk_nan_dropped = int(n_fits - lk_rows)
            expected_nan_t = int((~fin_t).sum())

            t_lk = np.asarray(lc.time.value, dtype=np.float64)
            q_lk = np.asarray(lc["sap_quality"].value, dtype=np.int32)
            c_lk = np.asarray(lc["cadenceno"].value, dtype=np.int64)

            if lk_nan_dropped == expected_nan_t and lk_rows == int(fin_t.sum()):
                lk_time_match = bool(np.array_equal(t_raw[fin_t], t_lk))
                lk_quality_match = bool(np.array_equal(obs_arrays["sap_quality"][fin_t], q_lk))
                lk_cadence_match = bool(np.array_equal(obs_arrays["cadenceno"][fin_t], c_lk))
            else:
                warnings_list.append(
                    f"{filename}: lk.read row delta ({lk_nan_dropped}) != NaN-TIME count ({expected_nan_t})"
                )
        except Exception as exc:
            lk_err = str(exc)
            warnings_list.append(f"{filename}: lightkurve cross-check failed: {lk_err}")

        nan_t_count = int((~np.isfinite(obs_arrays["time_bkjd"])).sum())
        nonfin_pf_count = int((~np.isfinite(obs_arrays["pdcsap_flux"])).sum())
        def_bm_count = int(((obs_arrays["sap_quality"].astype(np.int64) & default_bitmask_val) != 0).sum())

        # Append in exact original order (no sorting, no deduplication, no filtering).
        for _, dst_key, _ in EXPECTED_FITS_COLUMNS:
            arrays_by_key[dst_key].append(obs_arrays[dst_key])
        arrays_by_key["quarter"].append(np.full(n_fits, quarter_num, dtype=np.int16))
        arrays_by_key["obs_index"].append(np.full(n_fits, obs_local_idx, dtype=np.int16))

        total_fits_rows += n_fits
        total_lk_rows += max(lk_rows, 0)
        total_nan_time_rows += nan_t_count
        total_nonfinite_pdcsap += nonfin_pf_count
        total_default_bm_rows += def_bm_count

        obs_records.append(
            {
                "obs_index": obs_local_idx,
                "obs_id": obs_id,
                "filename": filename,
                "local_fits_file": rel_fits,
                "fits_sha256": fits_sha256,
                "fits_size_bytes": fits_size_bytes,
                "quarter": quarter_num,
                "data_release": f"DR{data_rel}" if data_rel is not None else "",
                "fits_data_rel": int(data_rel) if data_rel is not None else None,
                "timesys": timesys,
                "bjdrefi": int(bjdrefi) if bjdrefi is not None else None,
                "bjdreff": float(bjdreff) if bjdreff is not None else None,
                "fits_row_count": n_fits,
                "extracted_row_count": n_fits,
                "nonfinite_time_rows": nan_t_count,
                "nonfinite_pdcsap_flux_rows": nonfin_pf_count,
                "default_bitmask_flagged_rows": def_bm_count,
                "quality_bitmask_applied": "none",
                "lk_read_row_count": lk_rows,
                "lk_read_dropped_nan_time_rows": lk_nan_dropped,
                "lk_finite_time_exact_match": lk_time_match,
                "lk_finite_quality_exact_match": lk_quality_match,
                "lk_finite_cadenceno_exact_match": lk_cadence_match,
                "lk_error": lk_err,
                "available_fits_columns": available_cols,
                "missing_expected_columns": missing_cols,
            }
        )

    # Save target NPZ atomically (only if at least one observation extracted).
    concat_arrays: dict[str, np.ndarray] = {}
    extracted_total_rows = 0
    if obs_records:
        for k, chunks in arrays_by_key.items():
            concat_arrays[k] = np.concatenate(chunks)
        extracted_total_rows = int(len(concat_arrays["time_bkjd"]))

        tmp_npz = npz_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_npz, **concat_arrays)
        tmp_npz.replace(npz_path)

    meta_payload = {
        "schema_version": "2.0",
        "track": "Track A",
        "stage": "Stage 2 - Raw Cadence Extraction",
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "lightkurve_version": str(lk.__version__),
        "quality_bitmask_applied": "none",
        "extraction_reader": (
            "astropy.io.fits (100% lossless raw FITS rows including TIME=NaN), "
            "cross-checked per-file against lightkurve.read(flux_column='pdcsap_flux', quality_bitmask='none')"
        ),
        "kepid": kepid,
        "kepoi_name": kepoi,
        "koi_disposition": disp,
        "usable_in_v1_split": usable_in_v1_split,
        "v1_split": v1_split,
        "koi_period": float(pilot_row["koi_period"]),
        "koi_time0bk": float(pilot_row["koi_time0bk"]),
        "koi_duration": float(pilot_row["koi_duration"]),
        "koi_depth": float(pilot_row["koi_depth"]),
        "kois_on_target_count": int(pilot_row.get("kois_on_target_count", 1)),
        "all_dispositions_on_target": str(pilot_row.get("all_dispositions_on_target", disp)),
        "time_format": "bkjd (BJD - 2454833.0)",
        "observation_count_expected": len(observations),
        "observation_count_extracted": len(obs_records),
        "total_fits_rows": total_fits_rows,
        "total_extracted_rows": extracted_total_rows,
        "total_lk_read_rows": total_lk_rows,
        "total_nonfinite_time_rows": total_nan_time_rows,
        "total_nonfinite_pdcsap_flux_rows": total_nonfinite_pdcsap,
        "total_default_bitmask_flagged_rows": total_default_bm_rows,
        "npz_file": str(npz_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "npz_size_bytes": int(npz_path.stat().st_size) if npz_path.is_file() else 0,
        "available_fits_columns_union": sorted(
            {c for o in obs_records for c in o["available_fits_columns"]}
        ),
        "missing_expected_columns": sorted(all_missing_cols),
        "warnings": warnings_list,
        "errors": errors_list,
        "observations": obs_records,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return {
        "kepid": kepid,
        "kepoi_name": kepoi,
        "koi_disposition": disp,
        "usable_in_v1_split": usable_in_v1_split,
        "v1_split": v1_split,
        "extracted": bool(len(obs_records) == len(observations) and len(errors_list) == 0),
        "npz_file": meta_payload["npz_file"],
        "meta_file": str(meta_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "observation_count_expected": len(observations),
        "observation_count_extracted": len(obs_records),
        "total_fits_rows": total_fits_rows,
        "total_extracted_rows": extracted_total_rows,
        "total_lk_read_rows": total_lk_rows,
        "total_nonfinite_time_rows": total_nan_time_rows,
        "total_nonfinite_pdcsap_flux_rows": total_nonfinite_pdcsap,
        "total_default_bitmask_flagged_rows": total_default_bm_rows,
        "quality_bitmask_applied": "none",
        "missing_expected_columns": ";".join(sorted(all_missing_cols)),
        "warning_count": len(warnings_list),
        "error_count": len(errors_list),
        "error_message": "; ".join(errors_list),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pilot_df = pd.read_csv(PILOT_PATH)
    v1_manifest_df = pd.read_csv(V1_MANIFEST_PATH).set_index("kepid")
    split_lookup = _load_v1_split_lookup()

    if len(pilot_df) != 100:
        print(f"[FAIL] Expected 100 pilot targets, found {len(pilot_df)}.")
        return 1

    print("=" * 72, flush=True)
    print("TRACK A v2 STAGE 2 — LOSSLESS RAW-CADENCE EXTRACTION", flush=True)
    print("=" * 72, flush=True)
    print(f"Targets          : {len(pilot_df)} (read-only from {PILOT_PATH.name})", flush=True)
    print(f"Output directory : {OUTPUT_DIR}", flush=True)
    print(f"Lightkurve ver.  : {lk.__version__}", flush=True)
    print(f"Quality bitmask  : 'none' (plus lossless astropy.io.fits for NaN-TIME)", flush=True)
    print("-" * 72, flush=True)

    manifest_rows: list[dict[str, Any]] = []
    for idx, (_, p_row) in enumerate(pilot_df.iterrows(), start=1):
        kepid = int(p_row["kepid"])
        if kepid not in v1_manifest_df.index:
            manifest_rows.append(
                {
                    "kepid": kepid,
                    "kepoi_name": str(p_row["kepoi_name"]).strip(),
                    "koi_disposition": str(p_row["koi_disposition"]).strip(),
                    "usable_in_v1_split": split_lookup.get(kepid, "unknown") in {"train", "val", "test"},
                    "v1_split": split_lookup.get(kepid, "unknown"),
                    "extracted": False,
                    "npz_file": "",
                    "meta_file": "",
                    "observation_count_expected": 0,
                    "observation_count_extracted": 0,
                    "total_fits_rows": 0,
                    "total_extracted_rows": 0,
                    "total_lk_read_rows": 0,
                    "total_nonfinite_time_rows": 0,
                    "total_nonfinite_pdcsap_flux_rows": 0,
                    "total_default_bitmask_flagged_rows": 0,
                    "quality_bitmask_applied": "none",
                    "missing_expected_columns": "",
                    "warning_count": 0,
                    "error_count": 1,
                    "error_message": "Target missing from v1 lightcurve_download_manifest.csv",
                }
            )
            continue

        row_res = extract_one_target(p_row, v1_manifest_df.loc[kepid], split_lookup)
        manifest_rows.append(row_res)

        if idx % 10 == 0 or idx == len(pilot_df) or row_res["error_count"] > 0:
            print(
                f"[{idx:>3}/100] KIC {kepid:<9} {row_res['kepoi_name']:<9} "
                f"split={row_res['v1_split']:<17} obs={row_res['observation_count_extracted']:>2} "
                f"rows={row_res['total_extracted_rows']:>6,} "
                f"lk={row_res['total_lk_read_rows']:>6,} "
                f"err={row_res['error_count']}",
                flush=True,
            )

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_csv = OUTPUT_DIR / "extraction_manifest_trackA_v2.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    npz_bytes = sum(p.stat().st_size for p in OUTPUT_DIR.glob("*.npz") if p.is_file())
    meta_bytes = sum(p.stat().st_size for p in OUTPUT_DIR.glob("*_meta.json") if p.is_file())
    elapsed = round(time.perf_counter() - t0, 2)

    summary = {
        "schema_version": "2.0",
        "track": "Track A",
        "stage": "Stage 2 - Raw Cadence Extraction",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "lightkurve_version": str(lk.__version__),
        "quality_bitmask_applied": "none",
        "targets_total": int(len(manifest_df)),
        "targets_extracted_ok": int((manifest_df["extracted"] == True).sum()),  # noqa: E712
        "targets_failed": int((manifest_df["extracted"] != True).sum()),  # noqa: E712
        "targets_usable_in_v1_split": int((manifest_df["usable_in_v1_split"] == True).sum()),  # noqa: E712
        "targets_excluded_in_v1_split": int((manifest_df["usable_in_v1_split"] == False).sum()),  # noqa: E712
        "observations_expected": int(manifest_df["observation_count_expected"].sum()),
        "observations_extracted": int(manifest_df["observation_count_extracted"].sum()),
        "total_fits_rows": int(manifest_df["total_fits_rows"].sum()),
        "total_extracted_rows": int(manifest_df["total_extracted_rows"].sum()),
        "total_lk_read_rows": int(manifest_df["total_lk_read_rows"].sum()),
        "total_nonfinite_time_rows": int(manifest_df["total_nonfinite_time_rows"].sum()),
        "total_nonfinite_pdcsap_flux_rows": int(manifest_df["total_nonfinite_pdcsap_flux_rows"].sum()),
        "total_default_bitmask_flagged_rows": int(manifest_df["total_default_bitmask_flagged_rows"].sum()),
        "total_warnings": int(manifest_df["warning_count"].sum()),
        "total_errors": int(manifest_df["error_count"].sum()),
        "npz_storage_mb": round(npz_bytes / (1024 * 1024), 2),
        "meta_storage_mb": round(meta_bytes / (1024 * 1024), 2),
        "manifest_file": str(manifest_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    summary_json = OUTPUT_DIR / "extraction_summary_trackA_v2.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("-" * 72, flush=True)
    print(f"Elapsed          : {elapsed:.2f}s", flush=True)
    print(f"Targets OK       : {summary['targets_extracted_ok']} / {summary['targets_total']}", flush=True)
    print(f"Observations     : {summary['observations_extracted']:,} / {summary['observations_expected']:,}", flush=True)
    print(f"Raw FITS rows    : {summary['total_fits_rows']:,}", flush=True)
    print(f"Extracted rows   : {summary['total_extracted_rows']:,}", flush=True)
    print(f"lk.read('none')  : {summary['total_lk_read_rows']:,} (dropped NaN-TIME: {summary['total_nonfinite_time_rows']:,})", flush=True)
    print(f"NPZ / Meta MB    : {summary['npz_storage_mb']:.2f} MB / {summary['meta_storage_mb']:.2f} MB", flush=True)
    print(f"Warnings / Errors: {summary['total_warnings']} / {summary['total_errors']}", flush=True)
    print("=" * 72, flush=True)
    return 0 if summary["targets_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
