"""Read-only Data Quality Monitor service (Track A & Track B).

Uses cached lightweight manifest/report checks (never re-hashes all 4,832 FITS
files per request) and explicitly states what the cached check covers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from backend.app.config import PROJECT_ROOT

DEFAULT_TRACKA_VER_PATH = (
    PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackA" / "extraction_verification_trackA_v2.json"
)
DEFAULT_TRACKA_PROC_DIR = PROJECT_ROOT / "data" / "processed_v2" / "trackA"
DEFAULT_TRACKA_PROV_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
)
DEFAULT_TRACKA_SPLIT_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
)
DEFAULT_TRACKB_VER_PATH = (
    PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackB" / "reports" / "acquisition_verification_trackB_v2.json"
)
DEFAULT_TRACKB_B3_SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "processed_v2" / "trackB" / "trackB_stageB3_summary.json"
)
DEFAULT_TRACKB_PROC_DIR = PROJECT_ROOT / "data" / "processed_v2" / "trackB"
DEFAULT_TRACKB_SPLIT_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackB" / "trackB_split_reference_v2.json"
)
DEFAULT_TRACKB_B4_LEAK_PATH = (
    PROJECT_ROOT / "data" / "evaluation_v2" / "trackB" / "stageB4" / "reports" / "leakage_and_reproducibility_report.json"
)


class QualityArtifactError(RuntimeError):
    """Raised when required data-quality source reports are missing or corrupted."""


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.exists():
        raise QualityArtifactError(f"Required quality artifact is unavailable: {label}.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QualityArtifactError(f"Failed to parse quality artifact: {label}.") from exc


def _check_conservation_exact(cons: dict[str, int]) -> bool:
    rem = (
        int(cons.get("removed_nonfinite_time", 0))
        + int(cons.get("removed_nonfinite_flux", 0))
        + int(cons.get("removed_nonpositive_flux", 0))
        + int(cons.get("removed_quality_flag", 0))
        + int(cons.get("removed_duplicate_timestamps", 0))
        + int(cons.get("removed_positive_outliers", 0))
        + int(cons.get("removed_isolated_negative_glitches", 0))
    )
    return int(cons.get("raw_cadences", -1)) - rem == int(cons.get("clean_cadences", -2))


class QualityMonitorServiceV2:
    """Cached, read-only summary over Track A & Track B data-quality reports."""

    def __init__(
        self,
        cache_ttl_seconds: float = 60.0,
        tracka_ver_path: Path = DEFAULT_TRACKA_VER_PATH,
        tracka_proc_dir: Path = DEFAULT_TRACKA_PROC_DIR,
        tracka_prov_path: Path = DEFAULT_TRACKA_PROV_PATH,
        tracka_split_path: Path = DEFAULT_TRACKA_SPLIT_PATH,
        trackb_ver_path: Path = DEFAULT_TRACKB_VER_PATH,
        trackb_b3_summary_path: Path = DEFAULT_TRACKB_B3_SUMMARY_PATH,
        trackb_proc_dir: Path = DEFAULT_TRACKB_PROC_DIR,
        trackb_split_path: Path = DEFAULT_TRACKB_SPLIT_PATH,
        trackb_b4_leak_path: Path = DEFAULT_TRACKB_B4_LEAK_PATH,
    ) -> None:
        self.cache_ttl_seconds = cache_ttl_seconds
        self.tracka_ver_path = tracka_ver_path
        self.tracka_proc_dir = tracka_proc_dir
        self.tracka_prov_path = tracka_prov_path
        self.tracka_split_path = tracka_split_path
        self.trackb_ver_path = trackb_ver_path
        self.trackb_b3_summary_path = trackb_b3_summary_path
        self.trackb_proc_dir = trackb_proc_dir
        self.trackb_split_path = trackb_split_path
        self.trackb_b4_leak_path = trackb_b4_leak_path

        self._cached_payload: dict[str, Any] | None = None
        self._cached_at: float = 0.0

    def get_quality_payload(self, force_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force_refresh and self._cached_payload is not None and (now - self._cached_at) < self.cache_ttl_seconds:
            return {**self._cached_payload, "served_from_cache": True}

        ta_ver = _load_json(self.tracka_ver_path, "trackA/extraction_verification_trackA_v2.json")
        ta_prov = _load_json(self.tracka_prov_path, "trackA/koi_provenance_v2.json")
        ta_split = _load_json(self.tracka_split_path, "trackA/trackA_split_reference_v2.json")
        ta_def = _load_json(
            self.tracka_proc_dir / "default_policyA" / "preprocessing_report_v2.json",
            "trackA/default_policyA/preprocessing_report_v2.json",
        )
        ta_hard = _load_json(
            self.tracka_proc_dir / "hard_policyB" / "preprocessing_report_v2.json",
            "trackA/hard_policyB/preprocessing_report_v2.json",
        )

        tb_ver = _load_json(self.trackb_ver_path, "trackB/acquisition_verification_trackB_v2.json")
        tb_b3 = _load_json(self.trackb_b3_summary_path, "trackB/trackB_stageB3_summary.json")
        tb_split = _load_json(self.trackb_split_path, "trackB/trackB_split_reference_v2.json")
        tb_leak = _load_json(self.trackb_b4_leak_path, "trackB/leakage_and_reproducibility_report.json")

        # Track A per-config window counts
        ta_configs: list[dict[str, Any]] = []
        for cfg in ("default_policyA", "default_policyB", "default_policyC", "default_policyD", "hard_policyB"):
            rp = self.tracka_proc_dir / cfg / "preprocessing_report_v2.json"
            if not rp.exists():
                continue
            rep = _load_json(rp, f"trackA/{cfg}/preprocessing_report_v2.json")
            ta_configs.append(
                {
                    "config_name": cfg,
                    "quality_bitmask_value": rep.get("quality_bitmask_value"),
                    "targets_usable": rep.get("targets_processed_usable"),
                    "targets_rejected": rep.get("targets_rejected"),
                    "total_windows": rep.get("total_extracted_windows"),
                    "windows_confirmed": rep.get("total_windows_confirmed"),
                    "windows_false_positive": rep.get("total_windows_false_positive"),
                    "conservation_exact_passed": _check_conservation_exact(rep.get("conservation_totals", {})),
                    "sibling_core_overlap_windows": rep.get("windows_with_sibling_core_overlap"),
                    "sibling_oot_masked_windows": rep.get("windows_with_sibling_oot_baseline_masked"),
                }
            )

        # Track B per-config window counts
        tb_configs: list[dict[str, Any]] = []
        for cfg in ("default_policyA", "default_policyB", "hard_policyB"):
            r = tb_b3.get("runs", {}).get(cfg)
            if not r:
                continue
            tb_configs.append(
                {
                    "config_name": cfg,
                    "quality_bitmask_value": r.get("quality_bitmask_value"),
                    "targets_input": r.get("targets_input"),
                    "targets_usable": r.get("targets_usable"),
                    "targets_rejected": r.get("targets_rejected"),
                    "total_windows": r.get("total_windows"),
                    "windows_confirmed": r.get("windows_confirmed"),
                    "windows_false_positive": r.get("windows_false_positive"),
                    "conservation_exact_passed": _check_conservation_exact(r.get("conservation_totals", {})),
                    "sibling_core_overlap_windows": r.get("windows_with_sibling_core_overlap"),
                    "sibling_oot_masked_windows": r.get("windows_with_sibling_oot_baseline_masked"),
                    "oot_fallback_055_windows": r.get("windows_with_oot_fallback_055"),
                    "windows_with_core_nonzero_quality": r.get("windows_with_core_nonzero_quality"),
                }
            )

        tb_runs = tb_b3.get("runs", {})
        tb_def_cons = tb_runs.get("default_policyA", {}).get("conservation_totals", {})
        tb_hard_cons = tb_runs.get("hard_policyB", {}).get("conservation_totals", {})
        tb_rej = tb_runs.get("default_policyA", {}).get("rejected_targets", [])

        # Multi-KOI FP split concentration directly from frozen split summary
        tb_sp_sum = tb_split.get("summary", {})
        multi_fp_by_split = {
            sn: int(tb_sp_sum.get(sn, {}).get("false_positive_multi_koi", 0))
            for sn in ("train", "val", "test")
        }

        payload: dict[str, Any] = {
            "verification_scope": "lightweight_cached_manifest_check",
            "served_from_cache": False,
            "cache_ttl_seconds": self.cache_ttl_seconds,
            "verification_disclaimer": (
                "Dashboard status reads cached verification JSON reports and lightweight manifest state. "
                "It does NOT re-hash all 4,832 Track B FITS files or every underlying binary array on each request."
            ),
            "label_provenance": {
                "label_column": ta_prov.get("labels", {}).get("label_column_used", "koi_disposition"),
                "release_alignment_status": ta_prov.get("labels", {}).get("release_alignment_status", "unverified_cumulative_vs_dr25"),
                "warning": ta_prov.get("labels", {}).get("dr25_alignment_warning"),
            },
            "track_a": {
                "acquisition_status": ta_ver.get("status"),
                "targets_in_manifest": ta_ver.get("targets_in_manifest"),
                "targets_verified": ta_ver.get("targets_verified"),
                "targets_usable": ta_ver.get("targets_usable_in_v1_split"),
                "unique_fits_files": ta_ver.get("unique_fits_files_verified"),
                "issues_count": ta_ver.get("issue_count", 0),
                "excluded_targets": ta_split.get("excluded", []),
                "conservation_equation": ta_def.get("conservation_equation"),
                "conservation_default": ta_def.get("conservation_totals"),
                "conservation_default_exact": _check_conservation_exact(ta_def.get("conservation_totals", {})),
                "conservation_hard": ta_hard.get("conservation_totals"),
                "conservation_hard_exact": _check_conservation_exact(ta_hard.get("conservation_totals", {})),
                "overlap_diagnostics": {
                    "default_bitmask": ta_def.get("diagnostics", {}).get("overlap_nonfinite_time_vs_default_bitmask"),
                    "hard_bitmask": ta_def.get("diagnostics", {}).get("overlap_nonfinite_time_vs_hard_bitmask"),
                },
                "invalid_flux_err_sanitized": ta_def.get("diagnostics", {}).get("invalid_flux_err_sanitized"),
                "configurations": ta_configs,
            },
            "track_b": {
                "acquisition_status": tb_ver.get("status"),
                "targets_acquired": tb_ver.get("targets_verified"),
                "targets_usable_after_b3": tb_runs.get("default_policyA", {}).get("targets_usable"),
                "unique_fits_files": tb_ver.get("unique_fits_files"),
                "disk_usage_mb": tb_ver.get("disk_usage_mb"),
                "issues_count": tb_ver.get("issue_count", 0),
                "b2_to_b3_note": (
                    "Stage B2 acquired and verified 300 targets (marked 'included' in the immutable B2 ledger "
                    "prior to B3 extraction). Stage B3 produced 299 usable targets after KIC 7117003 yielded "
                    "zero usable transit windows."
                ),
                "attrition_cases": tb_rej,
                "multi_koi_fp_by_split": multi_fp_by_split,
                "multi_koi_fp_note": (
                    "All 4 selected multi-KOI FALSE POSITIVE targets reside in the training split "
                    "(validation=0, test=0). All 8 multi-KOI test targets are CONFIRMED."
                ),
                "conservation_default": tb_def_cons,
                "conservation_default_exact": _check_conservation_exact(tb_def_cons),
                "conservation_hard": tb_hard_cons,
                "conservation_hard_exact": _check_conservation_exact(tb_hard_cons),
                "overlap_diagnostics": tb_b3.get("overlap_diagnostics_all_300_targets", {}),
                "nan_time_overlap_explanation": (
                    "Every nonfinite timestamp (820,909 rows) also carries a DEFAULT/HARD quality bitmask flag. "
                    "Sequential removal exits nonfinite timestamps in Stage 1 and nonfinite fluxes in Stage 2, "
                    "preventing double-counting. Under DEFAULT_BITMASK, all 384,095 finite-time flagged rows "
                    "also have NaN flux, which is why sequential removed_quality_flag equals 0."
                ),
                "invalid_flux_err_sanitized": tb_runs.get("default_policyA", {}).get("invalid_flux_err_sanitized", 0),
                "configurations": tb_configs,
                "stage_b4_verification": {
                    "test_set_firewall_verified": tb_leak.get("test_set_firewall_verified"),
                    "pre_vs_post_hashes_identical": tb_leak.get("pre_vs_post_hashes_identical"),
                    "v1_mismatches": tb_leak.get("post_training_verification", {}).get("v1_mismatches"),
                    "b1_hashes_verified": tb_leak.get("post_training_verification", {}).get("b1_hashes_verified"),
                    "b3_tensor_label_meta_hashes_verified": tb_leak.get("post_training_verification", {}).get(
                        "b3_tensor_label_meta_hashes_verified"
                    ),
                },
            },
        }
        self._cached_payload = payload
        self._cached_at = now
        return payload
