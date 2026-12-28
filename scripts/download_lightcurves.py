"""Download authentic NASA Kepler long-cadence light curves using Lightkurve + STScI/MAST.

Data sources:
- --source auto (default): Uses the official STScI/MAST public Kepler DR25 archive
  mirror on AWS S3 (stpubdata.s3.amazonaws.com/kepler/public/lightcurves/), with
  automatic fallback to archive.stsci.edu/pub/kepler/lightcurves/.
  (Note: astroquery/MAST Discovery Portal API at mast.stsci.edu/api/v0/invoke
  occasionally returns HTTP 500; pass --source mast to force Lightkurve's MAST API.)
- Every downloaded FITS file is verified and parsed with lightkurve.read().

Preserved outputs:
- Unmodified NASA/MAST FITS files: data/raw/lightcurves/fits/KIC_{kepid}/*.fits
- Extracted unmodified arrays    : data/raw/lightcurves/KIC_{kepid}_{kepoi_name}.npz
  (time_bkjd, pdcsap_flux, pdcsap_flux_err, sap_flux, sap_flux_err, quality,
   cadenceno, quarter, obs_index)
- Full provenance sidecar JSON   : data/raw/lightcurves/KIC_{kepid}_{kepoi_name}_meta.json
- Pilot download manifest CSV    : data/metadata/lightcurve_download_manifest.csv
- Pilot download JSON summary    : data/metadata/lightcurve_download_summary.json

Scientific safeguards:
- Strictly preserves BKJD time (BJD - 2454833.0), matching koi_time0bk.
- Verifies FITS KEPLERID matches the requested kepid.
- Preserves raw flux & quality flags with NO preprocessing, smoothing, or filtering.
- Preserves all 7 KOI-level metadata fields for every downloaded light curve.
- Skips already-downloaded valid targets and cached FITS files unless --force is set.
"""

from __future__ import annotations

import argparse
import json
import re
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

# Silence Lightkurve's harmless optional oktopus/tpfmodel import warning.
warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")

import lightkurve as lk  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGETS_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "lightcurves"
DEFAULT_FITS_DIR = DEFAULT_OUTPUT_DIR / "fits"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "lightcurve_download_manifest.csv"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "data" / "metadata" / "lightcurve_download_summary.json"

REQUIRED_TARGET_COLUMNS = [
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
]

STSCIS3_BASE = "https://stpubdata.s3.amazonaws.com"
STSCI_HTTP_BASE = "https://archive.stsci.edu/pub/kepler/lightcurves"
LLC_FILENAME_RE = re.compile(r"kplr\d{9}-\d{13}_llc\.fits")
QUARTER_RE = re.compile(r"Q(\d+)", re.IGNORECASE)
USER_AGENT = "Exoplanet-Detection-BTech-Project/1.0"


def kepid_to_kepler_prefix(kepid: int) -> tuple[str, str]:
    padded = f"{int(kepid):09d}"
    return padded[:4], padded


def to_relative_posix(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def safe_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val).strip()


def extract_float_array(lc: Any, col_name: str, length: int) -> np.ndarray:
    try:
        if col_name in lc.colnames:
            arr = lc[col_name]
            if hasattr(arr, "value"):
                return np.asarray(arr.value, dtype=np.float64)
            return np.asarray(arr, dtype=np.float64)
    except Exception:
        pass
    return np.full(length, np.nan, dtype=np.float64)


def convert_to_bkjd(lc: Any) -> tuple[np.ndarray, str, bool]:
    orig_format = str(getattr(lc.time, "format", "unknown")).lower()
    if orig_format == "bkjd":
        return np.asarray(lc.time.value, dtype=np.float64), orig_format, False
    if orig_format in {"jd", "mjd"}:
        return np.asarray(lc.time.jd - 2454833.0, dtype=np.float64), orig_format, True
    raise ValueError(f"Unexpected light-curve time format '{orig_format}' (expected 'bkjd').")


def load_existing_target_manifest(
    target: dict[str, Any],
    npz_path: Path,
    meta_path: Path,
) -> dict[str, Any] | None:
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("kepid", -1)) != int(target["kepid"]):
            return None
        if str(meta.get("kepoi_name", "")) != str(target["kepoi_name"]):
            return None
        observations = meta.get("observations", [])
        if not observations:
            return None
        obs_ids = [str(o.get("obs_id", "")).strip() for o in observations if o.get("obs_id")]
        quarters = sorted({int(o["quarter"]) for o in observations if int(o.get("quarter", -1)) >= 0})
        return {
            "kepid": int(target["kepid"]),
            "kepoi_name": str(target["kepoi_name"]),
            "disposition": str(target["koi_disposition"]),
            "downloaded": True,
            "local_file": to_relative_posix(npz_path),
            "meta_file": to_relative_posix(meta_path),
            "observation_count": int(meta.get("observation_count", len(observations))),
            "total_cadences": int(meta.get("total_cadences", 0)),
            "valid_flux_count": int(meta.get("valid_flux_count", 0)),
            "quarters": ",".join(str(q) for q in quarters),
            "source_backend": str(meta.get("source_backend", "")),
            "data_release": str(meta.get("data_release", "")),
            "time_format": str(meta.get("time_format", "bkjd")),
            "observation_identifiers": ";".join(obs_ids),
            "koi_period": float(target["koi_period"]),
            "koi_time0bk": float(target["koi_time0bk"]),
            "koi_duration": float(target["koi_duration"]),
            "koi_depth": float(target["koi_depth"]),
            "error_message": str(meta.get("partial_errors", "")),
            "status": "cached",
        }
    except Exception:
        return None


def list_llc_files_stsci_s3(kepid: int, timeout: int = 25) -> list[dict[str, str]]:
    """List official Kepler long-cadence FITS files on STScI public S3."""
    prefix4, padded = kepid_to_kepler_prefix(kepid)
    s3_prefix = f"kepler/public/lightcurves/{prefix4}/{padded}/"
    list_url = f"{STSCIS3_BASE}/?list-type=2&prefix={s3_prefix}"

    resp = requests.get(list_url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}")[0] + "}"

    files: list[dict[str, str]] = []
    seen: set[str] = set()
    for key_el in root.findall(f".//{ns}Key"):
        key_text = (key_el.text or "").strip()
        filename = key_text.rsplit("/", 1)[-1]
        if LLC_FILENAME_RE.fullmatch(filename) and filename not in seen:
            seen.add(filename)
            files.append(
                {
                    "filename": filename,
                    "obs_id": filename.replace(".fits", ""),
                    "url": f"{STSCIS3_BASE}/{key_text}",
                    "backend": "stsci_s3_public",
                }
            )
    files.sort(key=lambda item: item["filename"])
    return files


def list_llc_files_stsci_http(kepid: int, timeout: int = 30) -> list[dict[str, str]]:
    """Fallback listing via STScI/MAST public HTTP directory."""
    prefix4, padded = kepid_to_kepler_prefix(kepid)
    dir_url = f"{STSCI_HTTP_BASE}/{prefix4}/{padded}/"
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


def download_fits_file(
    entry: dict[str, str],
    target_fits_dir: Path,
    timeout: int = 45,
    max_retries: int = 3,
    force: bool = False,
) -> tuple[Path | None, str]:
    """Download one FITS file (or reuse cached copy) safely."""
    dest = target_fits_dir / entry["filename"]
    if not force and dest.is_file() and dest.stat().st_size > 2880:
        # Minimum valid FITS block is 2880 bytes.
        return dest, ""

    target_fits_dir.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(
                entry["url"],
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            )
            resp.raise_for_status()
            data = resp.content
            if len(data) < 2880 or not data.startswith(b"SIMPLE"):
                raise ValueError(f"Invalid FITS payload ({len(data)} bytes)")
            tmp_path = dest.with_suffix(".fits.tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(dest)
            return dest, ""
        except Exception as exc:
            last_err = f"{entry['filename']} (attempt {attempt}): {exc}"
            if attempt < max_retries:
                time.sleep(1.5 * attempt)
    return None, last_err


def discover_products(
    kepid: int,
    source: str,
    target_fits_dir: Path,
    max_retries: int = 2,
) -> tuple[list[dict[str, str]], str, str]:
    """Return (product_entries, backend_used, error_message)."""
    errors: list[str] = []

    if source in {"auto", "stsci_s3"}:
        for attempt in range(1, max_retries + 1):
            try:
                items = list_llc_files_stsci_s3(kepid)
                if items:
                    return items, "stsci_s3_public", ""
                errors.append(f"stsci_s3 returned 0 _llc.fits files for KIC {kepid}")
                break
            except Exception as exc:
                errors.append(f"stsci_s3 attempt {attempt}: {exc}")
                if attempt < max_retries:
                    time.sleep(1.5 * attempt)
        if source == "stsci_s3":
            return [], "", "; ".join(errors)

    if source in {"auto", "stsci_http"}:
        for attempt in range(1, max_retries + 1):
            try:
                items = list_llc_files_stsci_http(kepid)
                if items:
                    return items, "stsci_mast_http", ""
                errors.append(f"stsci_http returned 0 _llc.fits files for KIC {kepid}")
                break
            except Exception as exc:
                errors.append(f"stsci_http attempt {attempt}: {exc}")
                if attempt < max_retries:
                    time.sleep(1.5 * attempt)
        if source == "stsci_http":
            return [], "", "; ".join(errors)

    if source == "mast":
        try:
            sr = lk.search_lightcurve(
                f"KIC {kepid}", mission="Kepler", author="Kepler", exptime="long"
            )
            if sr is None or len(sr) == 0:
                return [], "lightkurve_mast_api", f"No Kepler LLC products via MAST API for KIC {kepid}"
            entries: list[dict[str, str]] = []
            for idx in range(len(sr)):
                row = sr.table[idx]
                fn = safe_str(row["productFilename"]) if "productFilename" in sr.table.colnames else f"obs_{idx}.fits"
                obsid = safe_str(row["obsid"]) if "obsid" in sr.table.colnames else fn.replace(".fits", "")
                entries.append(
                    {
                        "filename": fn,
                        "obs_id": obsid,
                        "url": "",
                        "backend": "lightkurve_mast_api",
                        "_sr_row": sr[idx],  # type: ignore[dict-item]
                    }
                )
            return entries, "lightkurve_mast_api", ""
        except Exception as exc:
            return [], "", f"MAST API error: {exc}"

    return [], "", "; ".join(errors)


def download_one_target(
    target: dict[str, Any],
    output_dir: Path,
    fits_dir: Path,
    source: str = "auto",
    force: bool = False,
    max_quarters: int | None = None,
    file_workers: int = 4,
    max_retries: int = 2,
) -> dict[str, Any]:
    kepid = int(target["kepid"])
    kepoi_name = str(target["kepoi_name"]).strip()
    disposition = str(target["koi_disposition"]).strip()

    stem = f"KIC_{kepid}_{kepoi_name.replace(' ', '_')}"
    npz_path = output_dir / f"{stem}.npz"
    meta_path = output_dir / f"{stem}_meta.json"
    target_fits_dir = fits_dir / f"KIC_{kepid}"

    if not force:
        cached = load_existing_target_manifest(target, npz_path, meta_path)
        if cached is not None:
            return cached

    base_row: dict[str, Any] = {
        "kepid": kepid,
        "kepoi_name": kepoi_name,
        "disposition": disposition,
        "downloaded": False,
        "local_file": "",
        "meta_file": "",
        "observation_count": 0,
        "total_cadences": 0,
        "valid_flux_count": 0,
        "quarters": "",
        "source_backend": "",
        "data_release": "",
        "time_format": "",
        "observation_identifiers": "",
        "koi_period": float(target["koi_period"]),
        "koi_time0bk": float(target["koi_time0bk"]),
        "koi_duration": float(target["koi_duration"]),
        "koi_depth": float(target["koi_depth"]),
        "error_message": "",
        "status": "failed",
    }

    entries, backend_used, disc_err = discover_products(
        kepid=kepid,
        source=source,
        target_fits_dir=target_fits_dir,
        max_retries=max_retries,
    )
    if not entries:
        base_row["error_message"] = disc_err or "No Kepler long-cadence products found."
        base_row["status"] = "missing" if "0 _llc.fits" in disc_err else "failed"
        return base_row

    available_count = len(entries)
    if max_quarters is not None and max_quarters > 0:
        entries = entries[:max_quarters]

    # Download FITS files for this star concurrently (polite worker pool).
    downloaded_pairs: list[tuple[dict[str, str], Path]] = []
    obs_errors: list[str] = []

    if backend_used == "lightkurve_mast_api":
        for entry in entries:
            try:
                lc_obj = entry["_sr_row"].download(download_dir=str(target_fits_dir))  # type: ignore[attr-defined]
                if lc_obj is None:
                    obs_errors.append(f"{entry['filename']}: download returned None")
                    continue
                src_fn = lc_obj.meta.get("FILENAME")
                if src_fn and Path(str(src_fn)).is_file():
                    downloaded_pairs.append((entry, Path(str(src_fn))))
                else:
                    obs_errors.append(f"{entry['filename']}: local FITS path unavailable")
            except Exception as exc:
                obs_errors.append(f"{entry['filename']}: {exc}")
    else:
        with ThreadPoolExecutor(max_workers=max(1, file_workers)) as pool:
            future_map = {
                pool.submit(
                    download_fits_file,
                    entry,
                    target_fits_dir,
                    45,
                    3,
                    force,
                ): entry
                for entry in entries
            }
            for fut in as_completed(future_map):
                entry = future_map[fut]
                local_path, err = fut.result()
                if local_path is not None:
                    downloaded_pairs.append((entry, local_path))
                else:
                    obs_errors.append(err)

    downloaded_pairs.sort(key=lambda pair: pair[0]["filename"])

    if not downloaded_pairs:
        base_row["error_message"] = "; ".join(obs_errors) if obs_errors else "All FITS downloads failed."
        return base_row

    # Read each authentic FITS file using Lightkurve and preserve raw unmodified arrays.
    time_chunks: list[np.ndarray] = []
    flux_chunks: list[np.ndarray] = []
    flux_err_chunks: list[np.ndarray] = []
    sap_chunks: list[np.ndarray] = []
    sap_err_chunks: list[np.ndarray] = []
    quality_chunks: list[np.ndarray] = []
    cadence_chunks: list[np.ndarray] = []
    quarter_chunks: list[np.ndarray] = []
    obs_idx_chunks: list[np.ndarray] = []

    obs_records: list[dict[str, Any]] = []
    data_releases: set[str] = set()
    time_formats_seen: set[str] = set()

    for entry, fits_path in downloaded_pairs:
        try:
            lc = lk.read(fits_path)
        except Exception as exc:
            obs_errors.append(f"{entry['filename']}: lightkurve.read failed: {exc}")
            continue

        # Verify target ID inside the FITS header matches the requested kepid.
        fits_kepid = lc.meta.get("KEPLERID")
        if fits_kepid is not None and int(fits_kepid) != kepid:
            obs_errors.append(
                f"{entry['filename']}: KEPLERID mismatch (FITS={fits_kepid}, expected={kepid})"
            )
            continue

        try:
            t_bkjd, orig_fmt, converted = convert_to_bkjd(lc)
        except Exception as exc:
            obs_errors.append(f"{entry['filename']}: {exc}")
            continue

        n = len(t_bkjd)
        if n == 0:
            obs_errors.append(f"{entry['filename']}: empty cadence array")
            continue

        if "pdcsap_flux" in lc.colnames:
            primary_flux = extract_float_array(lc, "pdcsap_flux", n)
            primary_err = extract_float_array(lc, "pdcsap_flux_err", n)
            flux_col_used = "pdcsap_flux"
        else:
            primary_flux = np.asarray(lc.flux.value, dtype=np.float64)
            primary_err = np.asarray(lc.flux_err.value, dtype=np.float64)
            flux_col_used = "flux"

        sap_flux = extract_float_array(lc, "sap_flux", n)
        sap_err = extract_float_array(lc, "sap_flux_err", n)

        quality = (
            np.asarray(lc["quality"].value, dtype=np.int32)
            if "quality" in lc.colnames
            else np.zeros(n, dtype=np.int32)
        )
        cadenceno = (
            np.asarray(lc["cadenceno"].value, dtype=np.int64)
            if "cadenceno" in lc.colnames
            else np.full(n, -1, dtype=np.int64)
        )

        quarter_val = lc.meta.get("QUARTER")
        quarter_num = int(quarter_val) if quarter_val is not None else -1
        data_rel = safe_str(lc.meta.get("DATA_REL"))
        if data_rel:
            data_releases.add(f"DR{data_rel}")
        time_formats_seen.add(orig_fmt)

        valid_n = int((np.isfinite(t_bkjd) & np.isfinite(primary_flux)).sum())
        finite_t = t_bkjd[np.isfinite(t_bkjd)]
        obs_local_idx = len(obs_records)

        time_chunks.append(t_bkjd)
        flux_chunks.append(primary_flux)
        flux_err_chunks.append(primary_err)
        sap_chunks.append(sap_flux)
        sap_err_chunks.append(sap_err)
        quality_chunks.append(quality)
        cadence_chunks.append(cadenceno)
        quarter_chunks.append(np.full(n, quarter_num, dtype=np.int16))
        obs_idx_chunks.append(np.full(n, obs_local_idx, dtype=np.int16))

        obs_records.append(
            {
                "obs_index": obs_local_idx,
                "obs_id": entry["obs_id"],
                "filename": entry["filename"],
                "quarter": quarter_num,
                "data_release": f"DR{data_rel}" if data_rel else "",
                "obsmode": safe_str(lc.meta.get("OBSMODE")),
                "origin": safe_str(lc.meta.get("ORIGIN")),
                "checksum": safe_str(lc.meta.get("CHECKSUM")),
                "source_backend": entry.get("backend", backend_used),
                "source_url": entry.get("url", ""),
                "local_fits_file": to_relative_posix(fits_path),
                "fits_size_bytes": int(fits_path.stat().st_size),
                "flux_column_used": flux_col_used,
                "original_time_format": orig_fmt,
                "converted_to_bkjd": converted,
                "cadence_count": n,
                "valid_flux_count": valid_n,
                "time_min_bkjd": float(finite_t.min()) if len(finite_t) else None,
                "time_max_bkjd": float(finite_t.max()) if len(finite_t) else None,
            }
        )

    if not obs_records:
        base_row["error_message"] = "; ".join(obs_errors) if obs_errors else "No valid FITS parsed."
        return base_row

    # Sort chronologically across quarters while preserving every original value.
    time_all = np.concatenate(time_chunks)
    sort_order = np.argsort(time_all, kind="mergesort")

    time_all = time_all[sort_order]
    flux_all = np.concatenate(flux_chunks)[sort_order]
    flux_err_all = np.concatenate(flux_err_chunks)[sort_order]
    sap_all = np.concatenate(sap_chunks)[sort_order]
    sap_err_all = np.concatenate(sap_err_chunks)[sort_order]
    quality_all = np.concatenate(quality_chunks)[sort_order]
    cadence_all = np.concatenate(cadence_chunks)[sort_order]
    quarter_all = np.concatenate(quarter_chunks)[sort_order]
    obs_idx_all = np.concatenate(obs_idx_chunks)[sort_order]

    total_cadences = int(len(time_all))
    valid_flux_total = int((np.isfinite(time_all) & np.isfinite(flux_all)).sum())
    quarters = sorted({int(o["quarter"]) for o in obs_records if int(o["quarter"]) >= 0})
    obs_ids = [o["obs_id"] for o in obs_records]
    dr_str = ",".join(sorted(data_releases))

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        time_bkjd=time_all,
        pdcsap_flux=flux_all,
        pdcsap_flux_err=flux_err_all,
        sap_flux=sap_all,
        sap_flux_err=sap_err_all,
        quality=quality_all,
        cadenceno=cadence_all,
        quarter=quarter_all,
        obs_index=obs_idx_all,
    )
    tmp_npz.replace(npz_path)

    partial_err_str = "; ".join(obs_errors)
    meta_payload = {
        "kepid": kepid,
        "kepoi_name": kepoi_name,
        "koi_disposition": disposition,
        "koi_period": float(target["koi_period"]),
        "koi_time0bk": float(target["koi_time0bk"]),
        "koi_duration": float(target["koi_duration"]),
        "koi_depth": float(target["koi_depth"]),
        "kois_on_target_count": int(target.get("kois_on_target_count", 1)),
        "all_dispositions_on_target": str(target.get("all_dispositions_on_target", disposition)),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_backend": backend_used,
        "data_release": dr_str,
        "time_format": "bkjd",
        "time_offset_note": "BKJD = BJD - 2454833.0 (matches NASA KOI koi_time0bk)",
        "original_time_formats": sorted(time_formats_seen),
        "available_products_found": int(available_count),
        "observation_count": len(obs_records),
        "total_cadences": total_cadences,
        "valid_flux_count": valid_flux_total,
        "quarters": quarters,
        "npz_file": to_relative_posix(npz_path),
        "npz_size_bytes": int(npz_path.stat().st_size),
        "observations": obs_records,
        "partial_errors": partial_err_str,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    return {
        "kepid": kepid,
        "kepoi_name": kepoi_name,
        "disposition": disposition,
        "downloaded": True,
        "local_file": to_relative_posix(npz_path),
        "meta_file": to_relative_posix(meta_path),
        "observation_count": len(obs_records),
        "total_cadences": total_cadences,
        "valid_flux_count": valid_flux_total,
        "quarters": ",".join(str(q) for q in quarters),
        "source_backend": backend_used,
        "data_release": dr_str,
        "time_format": "bkjd",
        "observation_identifiers": ";".join(obs_ids),
        "koi_period": float(target["koi_period"]),
        "koi_time0bk": float(target["koi_time0bk"]),
        "koi_duration": float(target["koi_duration"]),
        "koi_depth": float(target["koi_depth"]),
        "error_message": partial_err_str,
        "status": "downloaded",
    }


def write_manifest_and_summary(
    rows: list[dict[str, Any]],
    manifest_path: Path,
    summary_path: Path,
    elapsed_s: float,
    output_dir: Path,
    fits_dir: Path,
) -> dict[str, Any]:
    manifest_cols = [
        "kepid",
        "kepoi_name",
        "disposition",
        "downloaded",
        "local_file",
        "observation_count",
        "valid_flux_count",
        "observation_identifiers",
        "error_message",
        "total_cadences",
        "quarters",
        "source_backend",
        "data_release",
        "time_format",
        "meta_file",
        "koi_period",
        "koi_time0bk",
        "koi_duration",
        "koi_depth",
    ]
    manifest_df = pd.DataFrame(rows)
    for col in manifest_cols:
        if col not in manifest_df.columns:
            manifest_df[col] = ""
    manifest_df = manifest_df[manifest_cols]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_csv(manifest_path, index=False)

    downloaded_df = manifest_df.loc[manifest_df["downloaded"] == True]  # noqa: E712
    failed_df = manifest_df.loc[manifest_df["downloaded"] != True]  # noqa: E712

    npz_bytes = sum(p.stat().st_size for p in output_dir.glob("*.npz") if p.is_file())
    fits_bytes = (
        sum(p.stat().st_size for p in fits_dir.rglob("*.fits") if p.is_file())
        if fits_dir.exists()
        else 0
    )

    by_class: dict[str, dict[str, int]] = {}
    for cls in sorted(manifest_df["disposition"].dropna().unique()):
        sub = manifest_df.loc[manifest_df["disposition"] == cls]
        dl_sub = sub.loc[sub["downloaded"] == True]  # noqa: E712
        by_class[str(cls)] = {
            "targeted": int(len(sub)),
            "downloaded": int(len(dl_sub)),
            "failed_or_missing": int(len(sub) - len(dl_sub)),
            "total_observations": int(dl_sub["observation_count"].sum()),
            "total_valid_flux": int(dl_sub["valid_flux_count"].sum()),
        }

    failed_targets = [
        {
            "kepid": int(r["kepid"]),
            "kepoi_name": str(r["kepoi_name"]),
            "disposition": str(r["disposition"]),
            "error_message": str(r["error_message"]),
        }
        for _, r in failed_df.iterrows()
    ]

    backends_used = sorted(
        {str(b) for b in downloaded_df["source_backend"].dropna().unique() if str(b)}
    )
    data_releases = sorted(
        {str(d) for d in downloaded_df["data_release"].dropna().unique() if str(d)}
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_s, 2),
        "manifest_file": to_relative_posix(manifest_path),
        "source_backends_used": backends_used,
        "data_releases": data_releases,
        "targets_processed": int(len(manifest_df)),
        "targets_downloaded": int(len(downloaded_df)),
        "targets_failed_or_missing": int(len(failed_df)),
        "total_quarter_observations": int(downloaded_df["observation_count"].sum()),
        "total_cadences": int(downloaded_df["total_cadences"].sum()),
        "total_valid_flux_points": int(downloaded_df["valid_flux_count"].sum()),
        "npz_storage_mb": round(npz_bytes / (1024 * 1024), 2),
        "raw_fits_storage_mb": round(fits_bytes / (1024 * 1024), 2),
        "time_format": "bkjd (BJD - 2454833.0)",
        "by_disposition": by_class,
        "failed_targets": failed_targets,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download authentic Kepler long-cadence light curves for pilot KOIs."
    )
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fits-dir", type=Path, default=DEFAULT_FITS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument(
        "--source",
        choices=["auto", "stsci_s3", "stsci_http", "mast"],
        default="auto",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-quarters", type=int, default=None)
    parser.add_argument("--file-workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    if not args.targets.is_file():
        print(f"[FAIL] Pilot targets file not found: {args.targets}", flush=True)
        return 1

    targets_df = pd.read_csv(args.targets)
    missing_cols = [c for c in REQUIRED_TARGET_COLUMNS if c not in targets_df.columns]
    if missing_cols:
        print(f"[FAIL] Missing required columns: {', '.join(missing_cols)}", flush=True)
        return 1

    if args.limit is not None and args.limit > 0:
        targets_df = targets_df.iloc[: args.limit].copy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.fits_dir.mkdir(parents=True, exist_ok=True)

    total = len(targets_df)
    print("=" * 72, flush=True)
    print(f"KEPLER LIGHT-CURVE ACQUISITION ({total} targets)", flush=True)
    print("=" * 72, flush=True)
    print(f"Targets file : {args.targets}", flush=True)
    print(f"Source mode  : {args.source}", flush=True)
    print(f"Output dir   : {args.output_dir}", flush=True)
    print(f"Raw FITS dir : {args.fits_dir}", flush=True)
    print(f"Max quarters : {args.max_quarters or 'ALL available'}", flush=True)
    print(f"File workers : {args.file_workers}", flush=True)
    print("-" * 72, flush=True)

    start_time = time.perf_counter()
    manifest_rows: list[dict[str, Any]] = []

    for i, (_, rec) in enumerate(targets_df.iterrows(), start=1):
        target_dict = rec.to_dict()
        kepid = int(target_dict["kepid"])
        kepoi = str(target_dict["kepoi_name"])
        disp = str(target_dict["koi_disposition"])

        t0 = time.perf_counter()
        result = download_one_target(
            target=target_dict,
            output_dir=args.output_dir,
            fits_dir=args.fits_dir,
            source=args.source,
            force=args.force,
            max_quarters=args.max_quarters,
            file_workers=args.file_workers,
            max_retries=args.retries,
        )
        dt = time.perf_counter() - t0
        status = result.pop("status", "done").upper()
        manifest_rows.append(result)

        if result["downloaded"]:
            note = " | partial err" if result["error_message"] else ""
            print(
                f"[{i:>3}/{total}] [{status:<10}] KIC {kepid:<9} {kepoi:<9} "
                f"({disp:<14}) obs={result['observation_count']:>2} "
                f"valid={result['valid_flux_count']:>6,} ({dt:.1f}s){note}",
                flush=True,
            )
        else:
            print(
                f"[{i:>3}/{total}] [{status:<10}] KIC {kepid:<9} {kepoi:<9} "
                f"({disp:<14}) ERROR: {result['error_message'][:90]} ({dt:.1f}s)",
                flush=True,
            )

        if i % 10 == 0 or i == total:
            elapsed_now = time.perf_counter() - start_time
            write_manifest_and_summary(
                manifest_rows,
                args.manifest,
                args.summary,
                elapsed_now,
                args.output_dir,
                args.fits_dir,
            )

    elapsed_total = time.perf_counter() - start_time
    summary = write_manifest_and_summary(
        manifest_rows,
        args.manifest,
        args.summary,
        elapsed_total,
        args.output_dir,
        args.fits_dir,
    )

    print("-" * 72, flush=True)
    print(f"Completed in {elapsed_total:.1f}s", flush=True)
    print(
        f"Downloaded : {summary['targets_downloaded']} / {summary['targets_processed']} targets "
        f"({summary['total_quarter_observations']} quarter files, "
        f"{summary['total_valid_flux_points']:,} valid flux points)",
        flush=True,
    )
    print(f"Failed/Miss: {summary['targets_failed_or_missing']}", flush=True)
    print(
        f"Storage    : {summary['npz_storage_mb']} MB (.npz) | "
        f"{summary['raw_fits_storage_mb']} MB (raw FITS)",
        flush=True,
    )
    print(f"Manifest   : {args.manifest}", flush=True)
    print(f"Summary    : {args.summary}", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
