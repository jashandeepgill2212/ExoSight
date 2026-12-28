"""ExoSight — Stage B2: Track B DR25 FITS Acquisition & Lossless Extraction.

Protocol: ExoSight-TrackB-v2.0.1
Scope: Downloads unmodified official NASA/STScI Kepler DR25 long-cadence
       (_llc.fits) light curves for the frozen Track B 300-star cohort
       (150 CONFIRMED-only + 150 FALSE POSITIVE-only), promotes same-class
       backup queue candidates on failure with full split inheritance, and
       extracts 100% lossless raw cadences via astropy.io.fits (cross-checked
       against lightkurve.read(..., quality_bitmask='none')).

Strict protection:
- Never modifies koi_catalog.csv, any v1 artifact, any Track A artifact, or
  any Stage B1 artifact (including trackB_selection_ledger.csv).
- Writes ONLY under data/raw_v2/lightcurves/trackB/ and creates the new ledger
  at data/metadata_v2/trackB/trackB_selection_ledger_b2.csv.
- Zero preprocessing, zero quality filtering, zero sorting, zero training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

import lightkurve as lk  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
EXPECTED_CATALOG_SHA256 = "D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071"

TRACKA_PROV_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
TRACKB_META_DIR = PROJECT_ROOT / "data" / "metadata_v2" / "trackB"
QUEUE_PATH = TRACKB_META_DIR / "selection_queue_v2.csv"
SPLIT_REF_PATH = TRACKB_META_DIR / "trackB_split_reference_v2.json"
B1_LEDGER_PATH = TRACKB_META_DIR / "trackB_selection_ledger.csv"
B2_LEDGER_PATH = TRACKB_META_DIR / "trackB_selection_ledger_b2.csv"

OUT_ROOT = PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackB"
FITS_ROOT = OUT_ROOT / "fits"
NPZ_ROOT = OUT_ROOT / "npz"
META_ROOT = OUT_ROOT / "meta"
MANIFEST_ROOT = OUT_ROOT / "manifests"
REPORTS_ROOT = OUT_ROOT / "reports"

PROTOCOL_ID = "ExoSight-TrackB-v2.0.1"
PER_CLASS_TARGET = 150
MIN_FREE_DISK_GB = 10.0

STSCIS3_BASE = "https://stpubdata.s3.amazonaws.com"
STSCI_HTTP_BASE = "https://archive.stsci.edu/pub/kepler/lightcurves"
LLC_FILENAME_RE = re.compile(r"kplr\d{9}-\d{13}_llc\.fits")
USER_AGENT = "ExoSight-Research-Pipeline/2.0"

EXPECTED_B1_HASHES = {
    "selection_queue_v2.csv": "6E3265ECF05DFE4688DC72D97A8192EE74ED35594F0BA04085499E2C1542C7CD",
    "trackB_selection_ledger.csv": "0BA75AC94E520A33238F92A3C6B436AD1E61E6604068F218B3500320768DCD13",
    "trackB_split_reference_v2.json": "9787315C66962E2837B841A4954F2B36BA735C85C6ABBC03D8772A64F666E66B",
    "trackB_cohort_balance_v2.json": "A78AC251F7ACBE6C1074F94A75B47B1F4CF64E41BEE3F047495D604F84FCAD35",
    "trackB_selection_manifest_v2.json": "66662E1ED4BD7EF38064586B59452CB4764D12323A24BD7396311AE7A0E4C06A",
}

SPECIAL_CAP_OVERRIDE_KEPIDS = {3233043, 9153554, 12170648, 10527135, 7269881}

EXPECTED_FITS_COLUMNS = [
    ("TIME", "time_bkjd", np.float64),
    ("PDCSAP_FLUX", "pdcsap_flux", np.float64),
    ("PDCSAP_FLUX_ERR", "pdcsap_flux_err", np.float64),
    ("SAP_FLUX", "sap_flux", np.float64),
    ("SAP_FLUX_ERR", "sap_flux_err", np.float64),
    ("SAP_QUALITY", "sap_quality", np.int32),
    ("CADENCENO", "cadenceno", np.int64),
]

B2_LEDGER_COLUMNS = [
    "draw_rank",
    "queue_role",
    "original_kepid",
    "replaced_kepid",
    "kepid",
    "representative_kepoi",
    "koi_disposition",
    "multiplicity_full_catalog",
    "has_candidate_sibling",
    "koi_period_days",
    "window_regime",
    "inherited_split",
    "download_status",
    "available_quarters",
    "downloaded_quarters",
    "missing_quarters",
    "fits_file_count",
    "raw_cadence_rows",
    "usable_windows",
    "extraction_status",
    "failure_stage",
    "failure_reason",
    "final_inclusion_status",
    "star_seed",
    "npz_file",
    "meta_file",
]


def _sha256_upper(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _kepid_prefix(kepid: int) -> tuple[str, str]:
    padded = f"{int(kepid):09d}"
    return padded[:4], padded


def _clarified_regime(kepid: int, raw_regime: str) -> str:
    if int(kepid) in SPECIAL_CAP_OVERRIDE_KEPIDS:
        return "period_cap_overrides_floor"
    return str(raw_regime)


def verify_protected_inputs() -> dict[int, str]:
    cat_sha = _sha256_upper(CATALOG_PATH)
    if cat_sha != EXPECTED_CATALOG_SHA256:
        raise RuntimeError(f"Catalogue SHA-256 mismatch: {cat_sha}")

    for fn, exp in EXPECTED_B1_HASHES.items():
        act = _sha256_upper(TRACKB_META_DIR / fn)
        if act != exp:
            raise RuntimeError(f"Stage B1 hash mismatch: {fn} ({act})")

    prov = json.loads(TRACKA_PROV_PATH.read_text(encoding="utf-8"))
    for rel, exp in prov["v1_reference_hashes_sha256"].items():
        act = _sha256_upper(PROJECT_ROOT / rel)
        if act != exp:
            raise RuntimeError(f"Protected v1 hash mismatch: {rel}")

    amend = PROJECT_ROOT / "docs" / "EXOSIGHT_TRACKB_PROTOCOL_v2.0.1_AMENDMENT.md"
    if not amend.is_file():
        raise RuntimeError("Missing protocol amendment v2.0.1 document.")

    free_gb = shutil.disk_usage(PROJECT_ROOT).free / 1e9
    if free_gb < MIN_FREE_DISK_GB:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.1f} GB free (< {MIN_FREE_DISK_GB} GB).")

    sp = json.loads(SPLIT_REF_PATH.read_text(encoding="utf-8"))
    split_map: dict[int, str] = {}
    for k in sp["train_kepids"]:
        split_map[int(k)] = "train"
    for k in sp["val_kepids"]:
        split_map[int(k)] = "val"
    for k in sp["test_kepids"]:
        split_map[int(k)] = "test"
    if len(split_map) != 300:
        raise RuntimeError(f"Expected 300 primary split assignments, found {len(split_map)}")
    return split_map


def list_llc_products_s3(kepid: int, timeout: int = 25) -> list[dict[str, str]]:
    p4, padded = _kepid_prefix(kepid)
    prefix = f"kepler/public/lightcurves/{p4}/{padded}/"
    url = f"{STSCIS3_BASE}/?list-type=2&prefix={prefix}"
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    files: list[dict[str, str]] = []
    seen: set[str] = set()
    for el in root.findall(f".//{ns}Key"):
        key = (el.text or "").strip()
        fn = key.rsplit("/", 1)[-1]
        if LLC_FILENAME_RE.fullmatch(fn) and fn not in seen:
            seen.add(fn)
            files.append(
                {
                    "filename": fn,
                    "obs_id": fn.replace(".fits", ""),
                    "url": f"{STSCIS3_BASE}/{key}",
                    "backend": "stsci_s3_public",
                }
            )
    files.sort(key=lambda x: x["filename"])
    return files


def list_llc_products_http(kepid: int, timeout: int = 30) -> list[dict[str, str]]:
    p4, padded = _kepid_prefix(kepid)
    dir_url = f"{STSCI_HTTP_BASE}/{p4}/{padded}/"
    resp = requests.get(dir_url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    filenames = sorted(set(LLC_FILENAME_RE.findall(resp.text)))
    return [
        {
            "filename": fn,
            "obs_id": fn.replace(".fits", ""),
            "url": f"{dir_url}{fn}",
            "backend": "stsci_mast_http",
        }
        for fn in filenames
    ]


def discover_products(kepid: int, max_retries: int = 3) -> tuple[list[dict[str, str]], str, str]:
    errs: list[str] = []
    for attempt in range(1, max_retries + 1):
        try:
            items = list_llc_products_s3(kepid)
            if items:
                return items, "stsci_s3_public", ""
            errs.append(f"stsci_s3 returned 0 _llc.fits for KIC {kepid}")
            break
        except Exception as exc:
            errs.append(f"stsci_s3 attempt {attempt}: {exc}")
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

    for attempt in range(1, max_retries + 1):
        try:
            items = list_llc_products_http(kepid)
            if items:
                return items, "stsci_mast_http", ""
            errs.append(f"stsci_http returned 0 _llc.fits for KIC {kepid}")
            break
        except Exception as exc:
            errs.append(f"stsci_http attempt {attempt}: {exc}")
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

    return [], "", "; ".join(errs)


def download_one_fits(
    entry: dict[str, str],
    dest_dir: Path,
    timeout: int = 45,
    max_retries: int = 3,
) -> tuple[Path | None, str]:
    dest = dest_dir / entry["filename"]
    if dest.is_file() and dest.stat().st_size >= 2880:
        # Basic sanity check on cached file.
        with dest.open("rb") as fh:
            head = fh.read(6)
        if head == b"SIMPLE":
            return dest, ""

    dest_dir.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(entry["url"], timeout=timeout, headers={"User-Agent": USER_AGENT})
            resp.raise_for_status()
            payload = resp.content
            if len(payload) < 2880 or not payload.startswith(b"SIMPLE"):
                raise ValueError(f"Invalid FITS payload ({len(payload)} bytes)")
            tmp = dest.with_suffix(".fits.tmp")
            tmp.write_bytes(payload)
            tmp.replace(dest)
            return dest, ""
        except Exception as exc:
            last_err = f"{entry['filename']} (attempt {attempt}): {exc}"
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
    return None, last_err


def _try_load_cached_target(q_row: pd.Series, inherited_split: str, orig_kepid: int, replaced_kepid: str, queue_role: str) -> dict[str, Any] | None:
    kepid = int(q_row["kepid"])
    kepoi = str(q_row["representative_kepoi"]).strip()
    stem = f"KIC_{kepid}_{kepoi.replace(' ', '_')}"
    npz_path = NPZ_ROOT / f"{stem}.npz"
    meta_path = META_ROOT / f"{stem}_meta.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("kepid", -1)) != kepid or str(meta.get("kepoi_name", "")) != kepoi:
            return None
        if meta.get("quality_bitmask_applied") != "none":
            return None
        if int(meta.get("total_extracted_rows", 0)) != int(meta.get("total_fits_rows", -1)):
            return None
        if meta.get("observation_count_extracted", 0) <= 0:
            return None
        return {
            "draw_rank": int(q_row["draw_rank"]),
            "queue_role": queue_role,
            "original_kepid": orig_kepid,
            "replaced_kepid": replaced_kepid,
            "kepid": kepid,
            "representative_kepoi": kepoi,
            "koi_disposition": str(q_row["koi_disposition"]),
            "multiplicity_full_catalog": int(q_row["multiplicity_full_catalog"]),
            "has_candidate_sibling": bool(q_row["has_candidate_sibling"]),
            "koi_period_days": float(q_row["koi_period_days"]),
            "window_regime": _clarified_regime(kepid, str(q_row["window_regime"])),
            "inherited_split": inherited_split,
            "download_status": "cached_verified",
            "available_quarters": int(meta["available_products_found"]),
            "downloaded_quarters": int(meta["observation_count_extracted"]),
            "missing_quarters": int(meta["available_products_found"]) - int(meta["observation_count_extracted"]),
            "fits_file_count": int(meta["observation_count_extracted"]),
            "raw_cadence_rows": int(meta["total_extracted_rows"]),
            "usable_windows": "",
            "extraction_status": "ok",
            "failure_stage": "none",
            "failure_reason": "",
            "final_inclusion_status": "included",
            "star_seed": int(q_row["star_seed"]),
            "npz_file": str(npz_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "meta_file": str(meta_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        }
    except Exception:
        return None


def acquire_and_extract_one(
    q_row: pd.Series,
    queue_role: str,
    orig_kepid: int,
    replaced_kepid: str,
    inherited_split: str,
    file_workers: int = 6,
) -> dict[str, Any]:
    kepid = int(q_row["kepid"])
    kepoi = str(q_row["representative_kepoi"]).strip()
    disp = str(q_row["koi_disposition"]).strip()
    regime = _clarified_regime(kepid, str(q_row["window_regime"]))

    cached = _try_load_cached_target(q_row, inherited_split, orig_kepid, replaced_kepid, queue_role)
    if cached is not None:
        return cached

    base_rec: dict[str, Any] = {
        "draw_rank": int(q_row["draw_rank"]),
        "queue_role": queue_role,
        "original_kepid": orig_kepid,
        "replaced_kepid": replaced_kepid,
        "kepid": kepid,
        "representative_kepoi": kepoi,
        "koi_disposition": disp,
        "multiplicity_full_catalog": int(q_row["multiplicity_full_catalog"]),
        "has_candidate_sibling": bool(q_row["has_candidate_sibling"]),
        "koi_period_days": float(q_row["koi_period_days"]),
        "window_regime": regime,
        "inherited_split": inherited_split,
        "download_status": "failed",
        "available_quarters": 0,
        "downloaded_quarters": 0,
        "missing_quarters": 0,
        "fits_file_count": 0,
        "raw_cadence_rows": 0,
        "usable_windows": "",
        "extraction_status": "not_run",
        "failure_stage": "discovery",
        "failure_reason": "",
        "final_inclusion_status": "excluded_failed",
        "star_seed": int(q_row["star_seed"]),
        "npz_file": "",
        "meta_file": "",
    }

    entries, backend_used, disc_err = discover_products(kepid)
    if not entries:
        base_rec["failure_reason"] = disc_err or "No DR25 _llc.fits products discovered."
        return base_rec

    base_rec["available_quarters"] = len(entries)
    target_fits_dir = FITS_ROOT / f"KIC_{kepid}"
    dl_pairs: list[tuple[dict[str, str], Path]] = []
    dl_errs: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, file_workers)) as pool:
        futs = {pool.submit(download_one_fits, e, target_fits_dir): e for e in entries}
        for fut in as_completed(futs):
            e = futs[fut]
            lp, err = fut.result()
            if lp is not None:
                dl_pairs.append((e, lp))
            else:
                dl_errs.append(err)

    dl_pairs.sort(key=lambda pair: pair[0]["filename"])
    if not dl_pairs:
        base_rec["download_status"] = "failed"
        base_rec["missing_quarters"] = len(entries)
        base_rec["failure_stage"] = "download"
        base_rec["failure_reason"] = "; ".join(dl_errs)[:500]
        return base_rec

    base_rec["download_status"] = "downloaded" if not dl_errs else "partial_download"

    # Lossless raw extraction via astropy.io.fits + Lightkurve cross-check.
    arrays_by_key: dict[str, list[np.ndarray]] = {dst: [] for _, dst, _ in EXPECTED_FITS_COLUMNS}
    arrays_by_key["quarter"] = []
    arrays_by_key["obs_index"] = []

    obs_records: list[dict[str, Any]] = []
    extract_errs: list[str] = []
    warnings_list: list[str] = []
    total_fits_rows = 0
    total_nan_t = 0
    total_nonfin_pf = 0
    total_valid_pos = 0
    default_bm = int(lk.utils.KeplerQualityFlags.DEFAULT_BITMASK)
    total_def_bm = 0
    total_lk_rows = 0

    for entry, fits_path in dl_pairs:
        rel_fits = str(fits_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        fn = fits_path.name
        fits_sha = _sha256_upper(fits_path)
        fits_size = int(fits_path.stat().st_size)

        try:
            with fits.open(fits_path, memmap=False) as hdul:
                ph = hdul[0].header
                th = hdul[1].header
                d = hdul[1].data
                avail_cols = [str(c) for c in hdul[1].columns.names]
                n_fits = int(len(d))

                f_kepid = ph.get("KEPLERID")
                data_rel = ph.get("DATA_REL")
                obsmode = str(ph.get("OBSMODE", "")).strip().lower()
                q_val = ph.get("QUARTER")
                quarter_num = int(q_val) if q_val is not None else -1
                bjdrefi = th.get("BJDREFI")
                bjdreff = th.get("BJDREFF")
                timesys = str(th.get("TIMESYS", "")).strip()

                if f_kepid is not None and int(f_kepid) != kepid:
                    extract_errs.append(f"{fn}: KEPLERID mismatch ({f_kepid} != {kepid})")
                    continue
                if data_rel is None or int(data_rel) != 25:
                    extract_errs.append(f"{fn}: DATA_REL={data_rel} != 25")
                    continue
                if obsmode != "long cadence":
                    extract_errs.append(f"{fn}: OBSMODE='{obsmode}' != 'long cadence'")
                    continue
                if bjdrefi != 2454833 or (bjdreff is not None and float(bjdreff) != 0.0):
                    extract_errs.append(f"{fn}: unexpected BJDREF ({bjdrefi}, {bjdreff})")
                    continue

                missing_cols = [src for src, _, _ in EXPECTED_FITS_COLUMNS if src not in avail_cols]
                if missing_cols:
                    extract_errs.append(f"{fn}: missing required raw columns {missing_cols}")
                    continue

                obs_arrs: dict[str, np.ndarray] = {}
                for src, dst, dtype in EXPECTED_FITS_COLUMNS:
                    obs_arrs[dst] = np.asarray(d[src], dtype=dtype).copy()
        except Exception as exc:
            extract_errs.append(f"{fn}: FITS parse error: {exc}")
            continue

        # Cross-check with lightkurve.read(..., quality_bitmask="none").
        lk_rows = -1
        lk_nan_drop = -1
        lk_t_ok = lk_q_ok = lk_c_ok = False
        lk_err = ""
        try:
            lc = lk.read(fits_path, flux_column="pdcsap_flux", quality_bitmask="none")
            lk_rows = int(len(lc))
            t_raw = obs_arrs["time_bkjd"]
            fin_t = np.isfinite(t_raw)
            lk_nan_drop = n_fits - lk_rows
            if lk_nan_drop == int((~fin_t).sum()) and lk_rows == int(fin_t.sum()):
                lk_t_ok = bool(np.array_equal(t_raw[fin_t], np.asarray(lc.time.value, dtype=np.float64)))
                lk_q_ok = bool(np.array_equal(obs_arrs["sap_quality"][fin_t], np.asarray(lc["sap_quality"].value, dtype=np.int32)))
                lk_c_ok = bool(np.array_equal(obs_arrs["cadenceno"][fin_t], np.asarray(lc["cadenceno"].value, dtype=np.int64)))
            else:
                warnings_list.append(f"{fn}: lk row delta ({lk_nan_drop}) != NaN-TIME count ({int((~fin_t).sum())})")
        except Exception as exc:
            lk_err = str(exc)
            warnings_list.append(f"{fn}: lk cross-check error: {lk_err}")

        obs_local_idx = len(obs_records)
        for _, dst, _ in EXPECTED_FITS_COLUMNS:
            arrays_by_key[dst].append(obs_arrs[dst])
        arrays_by_key["quarter"].append(np.full(n_fits, quarter_num, dtype=np.int16))
        arrays_by_key["obs_index"].append(np.full(n_fits, obs_local_idx, dtype=np.int16))

        nan_t = int((~np.isfinite(obs_arrs["time_bkjd"])).sum())
        nonfin_pf = int((~np.isfinite(obs_arrs["pdcsap_flux"])).sum())
        valid_pos = int((np.isfinite(obs_arrs["time_bkjd"]) & np.isfinite(obs_arrs["pdcsap_flux"]) & (obs_arrs["pdcsap_flux"] > 0)).sum())
        def_bm_cnt = int(((obs_arrs["sap_quality"].astype(np.int64) & default_bm) != 0).sum())

        total_fits_rows += n_fits
        total_nan_t += nan_t
        total_nonfin_pf += nonfin_pf
        total_valid_pos += valid_pos
        total_def_bm += def_bm_cnt
        total_lk_rows += max(lk_rows, 0)

        obs_records.append(
            {
                "obs_index": obs_local_idx,
                "obs_id": entry["obs_id"],
                "filename": fn,
                "local_fits_file": rel_fits,
                "fits_sha256": fits_sha,
                "fits_size_bytes": fits_size,
                "source_backend": entry["backend"],
                "source_url": entry["url"],
                "quarter": quarter_num,
                "data_release": "DR25",
                "fits_data_rel": 25,
                "obsmode": "long cadence",
                "timesys": timesys,
                "bjdrefi": int(bjdrefi),
                "bjdreff": float(bjdreff) if bjdreff is not None else 0.0,
                "fits_row_count": n_fits,
                "extracted_row_count": n_fits,
                "nonfinite_time_rows": nan_t,
                "nonfinite_pdcsap_flux_rows": nonfin_pf,
                "valid_positive_pdcsap_rows": valid_pos,
                "default_bitmask_flagged_rows": def_bm_cnt,
                "quality_bitmask_applied": "none",
                "lk_read_row_count": lk_rows,
                "lk_read_dropped_nan_time_rows": lk_nan_drop,
                "lk_finite_time_exact_match": lk_t_ok,
                "lk_finite_quality_exact_match": lk_q_ok,
                "lk_finite_cadenceno_exact_match": lk_c_ok,
                "lk_error": lk_err,
                "available_fits_columns": avail_cols,
            }
        )

    if not obs_records or total_valid_pos == 0:
        base_rec["downloaded_quarters"] = len(obs_records)
        base_rec["missing_quarters"] = len(entries) - len(obs_records)
        base_rec["extraction_status"] = "failed"
        base_rec["failure_stage"] = "parse" if not obs_records else "extraction"
        base_rec["failure_reason"] = ("; ".join(extract_errs + dl_errs) or "Zero valid positive PDCSAP cadences")[:500]
        return base_rec

    # Save lossless NPZ + sidecar JSON atomically.
    stem = f"KIC_{kepid}_{kepoi.replace(' ', '_')}"
    NPZ_ROOT.mkdir(parents=True, exist_ok=True)
    META_ROOT.mkdir(parents=True, exist_ok=True)
    npz_path = NPZ_ROOT / f"{stem}.npz"
    meta_path = META_ROOT / f"{stem}_meta.json"

    concat_arrs = {k: np.concatenate(v) for k, v in arrays_by_key.items()}
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, **concat_arrs)
    tmp_npz.replace(npz_path)

    meta_payload = {
        "schema_version": "2.0.1",
        "protocol_id": PROTOCOL_ID,
        "track": "Track B",
        "stage": "Stage B2 - DR25 Acquisition & Lossless Extraction",
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "lightkurve_version": str(lk.__version__),
        "quality_bitmask_applied": "none",
        "kepid": kepid,
        "kepoi_name": kepoi,
        "koi_disposition": disp,
        "queue_role": queue_role,
        "original_kepid": orig_kepid,
        "replaced_kepid": replaced_kepid,
        "inherited_split": inherited_split,
        "koi_period": float(q_row["koi_period_days"]),
        "koi_time0bk": float(q_row["koi_time0bk"]),
        "koi_duration": float(q_row["koi_duration_hours"]),
        "koi_depth": float(q_row["koi_depth_ppm"]),
        "window_regime": regime,
        "multiplicity_full_catalog": int(q_row["multiplicity_full_catalog"]),
        "has_candidate_sibling": bool(q_row["has_candidate_sibling"]),
        "source_backend": backend_used,
        "data_release": "DR25",
        "time_format": "bkjd (BJD - 2454833.0)",
        "available_products_found": len(entries),
        "observation_count_extracted": len(obs_records),
        "total_fits_rows": total_fits_rows,
        "total_extracted_rows": int(len(concat_arrs["time_bkjd"])),
        "total_lk_read_rows": total_lk_rows,
        "total_nonfinite_time_rows": total_nan_t,
        "total_nonfinite_pdcsap_flux_rows": total_nonfin_pf,
        "total_valid_positive_pdcsap_rows": total_valid_pos,
        "total_default_bitmask_flagged_rows": total_def_bm,
        "npz_file": str(npz_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "npz_size_bytes": int(npz_path.stat().st_size),
        "warnings": warnings_list,
        "partial_download_errors": dl_errs,
        "partial_extract_errors": extract_errs,
        "observations": obs_records,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Partial download/parse errors are recorded; target still proceeds only if valid obs extracted.
    partial_note = "; ".join(dl_errs + extract_errs)[:500]
    base_rec.update(
        {
            "downloaded_quarters": len(obs_records),
            "missing_quarters": len(entries) - len(obs_records),
            "fits_file_count": len(obs_records),
            "raw_cadence_rows": int(len(concat_arrs["time_bkjd"])),
            "extraction_status": "ok" if not extract_errs else "partial_ok",
            "failure_stage": "none" if not partial_note else "partial_observation",
            "failure_reason": partial_note,
            "final_inclusion_status": "included",
            "npz_file": str(npz_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "meta_file": str(meta_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        }
    )
    return base_rec


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage B2 Track B DR25 acquisition & lossless extraction.")
    parser.add_argument("--file-workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    split_map = verify_protected_inputs()

    for d in (FITS_ROOT, NPZ_ROOT, META_ROOT, MANIFEST_ROOT, REPORTS_ROOT):
        d.mkdir(parents=True, exist_ok=True)

    queue_df = pd.read_csv(QUEUE_PATH)

    print("=" * 72, flush=True)
    print(f"STAGE B2 — TRACK B DR25 ACQUISITION & LOSSLESS EXTRACTION ({PROTOCOL_ID})", flush=True)
    print("=" * 72, flush=True)
    print(f"Target cohort  : {PER_CLASS_TARGET} CONFIRMED-only + {PER_CLASS_TARGET} FALSE POSITIVE-only", flush=True)
    print(f"Output root    : {OUT_ROOT}", flush=True)
    print(f"File workers   : {args.file_workers}", flush=True)
    print(f"Lightkurve ver : {lk.__version__}", flush=True)
    print("-" * 72, flush=True)

    ledger_records: list[dict[str, Any]] = []
    manifest_records: list[dict[str, Any]] = []
    class_counts = {"CONFIRMED": 0, "FALSE POSITIVE": 0}
    replacement_events: list[dict[str, Any]] = []
    exhausted_classes: list[str] = []

    for cls in ("CONFIRMED", "FALSE POSITIVE"):
        cls_q = queue_df.loc[queue_df["koi_disposition"] == cls].sort_values("draw_rank").reset_index(drop=True)
        prim_q = cls_q.loc[cls_q["queue_role"] == "primary"].reset_index(drop=True)
        bkp_q = cls_q.loc[cls_q["queue_role"] == "backup"].reset_index(drop=True)
        bkp_ptr = 0
        included_n = 0

        print(f"\n--- Class: {cls} ({len(prim_q)} primary, {len(bkp_q)} backup) ---", flush=True)

        for p_idx, p_row in prim_q.iterrows():
            orig_kepid = int(p_row["kepid"])
            inherited_split = split_map[orig_kepid]
            res = acquire_and_extract_one(
                p_row, "primary", orig_kepid, "", inherited_split, args.file_workers
            )
            ledger_records.append(res)
            manifest_records.append(res)

            if res["final_inclusion_status"] == "included":
                included_n += 1
            else:
                failed_kepid = orig_kepid
                print(
                    f"  [FAIL PRIM] KIC {failed_kepid} ({res['representative_kepoi']}): "
                    f"{res['failure_stage']} — {res['failure_reason'][:120]}",
                    flush=True,
                )
                # Promote next backup candidate(s) from same class until one passes.
                replaced_ok = False
                while bkp_ptr < len(bkp_q):
                    b_row = bkp_q.iloc[bkp_ptr]
                    bkp_ptr += 1
                    b_res = acquire_and_extract_one(
                        b_row,
                        "backup_replacement",
                        orig_kepid,
                        str(failed_kepid),
                        inherited_split,
                        args.file_workers,
                    )
                    ledger_records.append(b_res)
                    manifest_records.append(b_res)
                    if b_res["final_inclusion_status"] == "included":
                        included_n += 1
                        replaced_ok = True
                        replacement_events.append(
                            {
                                "class": cls,
                                "original_kepid": orig_kepid,
                                "failed_kepid": failed_kepid,
                                "replacement_kepid": int(b_res["kepid"]),
                                "replacement_draw_rank": int(b_res["draw_rank"]),
                                "replacement_kepoi": str(b_res["representative_kepoi"]),
                                "inherited_split": inherited_split,
                                "window_regime": str(b_res["window_regime"]),
                                "reason": res["failure_reason"],
                            }
                        )
                        print(
                            f"    [REPLACED] KIC {failed_kepid} -> KIC {b_res['kepid']} "
                            f"(rank {b_res['draw_rank']}, {b_res['representative_kepoi']}, split={inherited_split})",
                            flush=True,
                        )
                        break
                    else:
                        failed_kepid = int(b_res["kepid"])
                        print(
                            f"    [FAIL BKP] KIC {failed_kepid} (rank {b_res['draw_rank']}): "
                            f"{b_res['failure_stage']} — {b_res['failure_reason'][:100]}",
                            flush=True,
                        )
                if not replaced_ok:
                    exhausted_classes.append(cls)
                    print(f"  [CRITICAL] Backup queue exhausted for {cls}!", flush=True)

            if (p_idx + 1) % 25 == 0 or (p_idx + 1) == len(prim_q):
                print(
                    f"  [{cls[:4]} {p_idx+1:>3}/{len(prim_q)}] included={included_n} "
                    f"replacements={len([e for e in replacement_events if e['class']==cls])} "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        # Record all remaining untouched backups in the B2 ledger (complete audit trail).
        for b_idx in range(bkp_ptr, len(bkp_q)):
            br = bkp_q.iloc[b_idx]
            bkid = int(br["kepid"])
            ledger_records.append(
                {
                    "draw_rank": int(br["draw_rank"]),
                    "queue_role": "unused_backup",
                    "original_kepid": bkid,
                    "replaced_kepid": "",
                    "kepid": bkid,
                    "representative_kepoi": str(br["representative_kepoi"]),
                    "koi_disposition": cls,
                    "multiplicity_full_catalog": int(br["multiplicity_full_catalog"]),
                    "has_candidate_sibling": bool(br["has_candidate_sibling"]),
                    "koi_period_days": float(br["koi_period_days"]),
                    "window_regime": _clarified_regime(bkid, str(br["window_regime"])),
                    "inherited_split": "",
                    "download_status": "unused",
                    "available_quarters": "",
                    "downloaded_quarters": "",
                    "missing_quarters": "",
                    "fits_file_count": "",
                    "raw_cadence_rows": "",
                    "usable_windows": "",
                    "extraction_status": "not_run",
                    "failure_stage": "none",
                    "failure_reason": "",
                    "final_inclusion_status": "unused_backup",
                    "star_seed": int(br["star_seed"]),
                    "npz_file": "",
                    "meta_file": "",
                }
            )
        class_counts[cls] = included_n

    ledger_df = pd.DataFrame(ledger_records)[B2_LEDGER_COLUMNS]
    ledger_df.to_csv(B2_LEDGER_PATH, index=False)

    manifest_df = pd.DataFrame(manifest_records)[B2_LEDGER_COLUMNS]
    manifest_csv = MANIFEST_ROOT / "acquisition_manifest_trackB_v2.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    fits_bytes = sum(p.stat().st_size for p in FITS_ROOT.rglob("*.fits") if p.is_file())
    npz_bytes = sum(p.stat().st_size for p in NPZ_ROOT.glob("*.npz") if p.is_file())
    meta_bytes = sum(p.stat().st_size for p in META_ROOT.glob("*_meta.json") if p.is_file())

    inc_df = manifest_df.loc[manifest_df["final_inclusion_status"] == "included"]
    fail_df = manifest_df.loc[manifest_df["final_inclusion_status"] == "excluded_failed"]

    summary = {
        "schema_version": "2.0.1",
        "protocol_id": PROTOCOL_ID,
        "track": "Track B",
        "stage": "Stage B2 - DR25 Acquisition & Lossless Extraction",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "lightkurve_version": str(lk.__version__),
        "quality_bitmask_applied": "none",
        "included_by_class": class_counts,
        "included_total": int(len(inc_df)),
        "failed_attempts_total": int(len(fail_df)),
        "backup_replacements_count": len(replacement_events),
        "exhausted_classes": exhausted_classes,
        "replacement_events": replacement_events,
        "total_fits_files": int(inc_df["fits_file_count"].astype(int).sum()),
        "total_available_quarters": int(inc_df["available_quarters"].astype(int).sum()),
        "total_missing_quarters": int(inc_df["missing_quarters"].astype(int).sum()),
        "total_raw_cadence_rows": int(inc_df["raw_cadence_rows"].astype(int).sum()),
        "disk_usage_mb": {
            "fits": round(fits_bytes / (1024 * 1024), 2),
            "npz": round(npz_bytes / (1024 * 1024), 2),
            "meta_json": round(meta_bytes / (1024 * 1024), 2),
            "total": round((fits_bytes + npz_bytes + meta_bytes) / (1024 * 1024), 2),
        },
        "ledger_b2_path": str(B2_LEDGER_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "manifest_csv_path": str(manifest_csv.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    summary_path = MANIFEST_ROOT / "acquisition_summary_trackB_v2.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Re-verify protected inputs post-run.
    verify_protected_inputs()

    print("-" * 72, flush=True)
    print(f"Elapsed          : {summary['elapsed_seconds']:.2f}s", flush=True)
    print(f"Included         : {class_counts} (total={summary['included_total']})", flush=True)
    print(f"Failed / Repl.   : {summary['failed_attempts_total']} failed / {summary['backup_replacements_count']} replaced", flush=True)
    print(f"FITS / Rows      : {summary['total_fits_files']:,} files / {summary['total_raw_cadence_rows']:,} raw rows", flush=True)
    print(f"Disk (FITS+NPZ)  : {summary['disk_usage_mb']['fits']:.1f} MB + {summary['disk_usage_mb']['npz']:.1f} MB = {summary['disk_usage_mb']['total']:.1f} MB", flush=True)
    print("=" * 72, flush=True)
    return 0 if not exhausted_classes and summary["included_total"] == 300 else 1


if __name__ == "__main__":
    raise SystemExit(main())
