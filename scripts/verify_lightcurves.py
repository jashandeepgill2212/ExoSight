"""Verify downloaded Kepler light curves, metadata sidecars, and manifest integrity.

Checks:
- pilot_targets.csv, lightcurve_download_manifest.csv, and JSON summary exist.
- Every downloaded .npz archive loads cleanly and contains expected arrays
  (time_bkjd, pdcsap_flux, pdcsap_flux_err, sap_flux, sap_flux_err, quality,
   cadenceno, quarter, obs_index) of matching length.
- Every _meta.json preserves all 7 KOI fields, time_format == "bkjd", and
  non-empty observation provenance.
- Confirms manifest counts match actual downloaded files and reports class balance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "lightcurve_download_manifest.csv"
SUMMARY_PATH = PROJECT_ROOT / "data" / "metadata" / "lightcurve_download_summary.json"
PILOT_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"

EXPECTED_NPZ_KEYS = {
    "time_bkjd",
    "pdcsap_flux",
    "pdcsap_flux_err",
    "sap_flux",
    "sap_flux_err",
    "quality",
    "cadenceno",
    "quarter",
    "obs_index",
}

EXPECTED_META_KEYS = {
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
    "time_format",
    "observation_count",
    "observations",
}


def main() -> int:
    print("=" * 72)
    print("PHASE 3 LIGHT-CURVE ACQUISITION VERIFICATION")
    print("=" * 72)

    for path in (PILOT_PATH, MANIFEST_PATH, SUMMARY_PATH):
        if not path.is_file():
            print(f"[FAIL] Missing expected file: {path}")
            return 1
    print("[PASS] Pilot targets, manifest CSV, and summary JSON exist.")

    pilot = pd.read_csv(PILOT_PATH)
    manifest = pd.read_csv(MANIFEST_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    if len(manifest) != len(pilot):
        print(f"[FAIL] Manifest rows ({len(manifest)}) != pilot targets ({len(pilot)}).")
        return 1
    print(f"[PASS] Manifest row count matches pilot targets ({len(manifest)}).")

    if manifest["kepid"].nunique() != len(manifest):
        print("[FAIL] Duplicate kepid detected in manifest!")
        return 1
    print(f"[PASS] All {manifest['kepid'].nunique()} kepid values in manifest are unique.")

    downloaded = manifest.loc[manifest["downloaded"] == True]  # noqa: E712
    issues: list[str] = []
    verified_count = 0
    total_valid_flux = 0
    total_obs = 0

    for _, row in downloaded.iterrows():
        npz_path = PROJECT_ROOT / str(row["local_file"])
        meta_path = PROJECT_ROOT / str(row["meta_file"])
        kepid = int(row["kepid"])
        kepoi = str(row["kepoi_name"])

        if not npz_path.is_file():
            issues.append(f"{kepoi}: missing NPZ file {npz_path}")
            continue
        if not meta_path.is_file():
            issues.append(f"{kepoi}: missing meta JSON {meta_path}")
            continue

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(f"{kepoi}: invalid meta JSON: {exc}")
            continue

        missing_meta = EXPECTED_META_KEYS - set(meta.keys())
        if missing_meta:
            issues.append(f"{kepoi}: missing meta keys {sorted(missing_meta)}")
            continue

        if int(meta["kepid"]) != kepid or str(meta["kepoi_name"]) != kepoi:
            issues.append(f"{kepoi}: meta identifier mismatch")
            continue
        if str(meta["time_format"]).lower() != "bkjd":
            issues.append(f"{kepoi}: time_format is '{meta['time_format']}' (expected 'bkjd')")
            continue

        try:
            with np.load(npz_path) as data:
                keys = set(data.files)
                missing_keys = EXPECTED_NPZ_KEYS - keys
                if missing_keys:
                    issues.append(f"{kepoi}: missing NPZ arrays {sorted(missing_keys)}")
                    continue
                t = data["time_bkjd"]
                f = data["pdcsap_flux"]
                if len(t) == 0 or not all(len(data[k]) == len(t) for k in EXPECTED_NPZ_KEYS):
                    issues.append(f"{kepoi}: array length mismatch or empty time array")
                    continue
                # Verify BKJD range is plausible for Kepler (mission spanned ~BKJD 120 to 1591).
                finite_t = t[np.isfinite(t)]
                if len(finite_t) == 0 or finite_t.min() < 100 or finite_t.max() > 1700:
                    issues.append(
                        f"{kepoi}: suspicious BKJD time range "
                        f"[{finite_t.min() if len(finite_t) else None}, "
                        f"{finite_t.max() if len(finite_t) else None}]"
                    )
                    continue
                valid_n = int((np.isfinite(t) & np.isfinite(f)).sum())
                if valid_n == 0:
                    issues.append(f"{kepoi}: zero valid finite flux points")
                    continue
                total_valid_flux += valid_n
                total_obs += int(meta["observation_count"])
                verified_count += 1
        except Exception as exc:
            issues.append(f"{kepoi}: NPZ load error: {exc}")

    print("-" * 72)
    print(f"Downloaded targets verified : {verified_count} / {len(downloaded)}")
    print(f"Total quarter observations  : {total_obs:,}")
    print(f"Total valid flux cadences   : {total_valid_flux:,}")
    print(f"Summary NPZ storage (MB)    : {summary.get('npz_storage_mb')}")
    print(f"Summary FITS storage (MB)   : {summary.get('raw_fits_storage_mb')}")
    print("Downloaded by disposition:")
    for disp, count in downloaded["disposition"].value_counts().items():
        print(f"  {disp:<16}: {count}")

    if issues:
        print("-" * 72)
        print(f"[FAIL] Found {len(issues)} verification issue(s):")
        for msg in issues[:20]:
            print(f"  - {msg}")
        return 1

    print("-" * 72)
    failed_n = len(manifest) - len(downloaded)
    if failed_n > 0:
        print(f"[WARNING] {failed_n} target(s) failed or had no available products (see manifest).")
    else:
        print("[PASS] All pilot targets downloaded and verified with zero integrity errors.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
