"""Track A v2 — Stage 3: Scientific Preprocessing with Conservation Accounting & Ablations.

Strict isolation:
- Reads ONLY lossless Stage 2 archives under data/raw_v2/lightcurves/trackA/,
  Stage 1 split reference under data/metadata_v2/trackA/trackA_split_reference_v2.json,
  and read-only sibling catalogue data/raw/koi_catalog.csv.
- Writes ONLY under data/processed_v2/trackA/<run_name>/.
- Never modifies v1 artifacts, Stage 1 metadata, or Stage 2 raw extractions.
- Reuses DEFAULT_CONFIG, compute_robust_sigma, compute_predicted_transits,
  compute_window_half_width, KEPLER_LC_CADENCE_DAYS, and LABEL_MAP directly
  from ml.training.preprocess_lightcurves (no duplicate formulas).

Key scientific guarantees:
1. Mutually exclusive sequential row-removal accounting with exact conservation:
     raw_cadences - sum(removed_*) == clean_cadences
2. Explicit overlap diagnostics between TIME=NaN and quality-bitmask flags
   (intersection, union, exclusive sets) — never double-counted in removal stages.
3. Duplicate timestamp groups & surplus rows documented separately; SAP_QUALITY is
   preserved across collapsed duplicate groups via bitwise OR.
4. Invalid flux uncertainties sanitized to NaN in place WITHOUT dropping cadences.
5. Overlapping per-bit Kepler quality diagnostics reported separately for raw,
   Stage-3 survivors (entering quality filter), clean, and per-window / transit core.
6. Sibling-KOI interval contamination tracked across ALL known sibling KOIs
   (including CANDIDATE) for core, buffer, and OOT regions. Under Policy B/C,
   sibling cadences are masked ONLY when computing OOT baseline statistics —
   secondary dips remain present in the CNN input tensor (documented explicitly).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")
from lightkurve.utils import KeplerQualityFlags  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import (  # noqa: E402
    DEFAULT_CONFIG,
    KEPLER_LC_CADENCE_DAYS,
    LABEL_MAP,
    compute_predicted_transits,
    compute_robust_sigma,
    compute_window_half_width,
)

CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
STAGE1_SPLIT_REF_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
)
STAGE2_DIR = PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackA"
STAGE2_MANIFEST_PATH = STAGE2_DIR / "extraction_manifest_trackA_v2.csv"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed_v2" / "trackA"

DEFAULT_BITMASK = int(KeplerQualityFlags.DEFAULT_BITMASK)  # 1130799 (0x11412f)
HARD_BITMASK = int(KeplerQualityFlags.HARD_BITMASK)  # 1664431 (0x1965af)
KNOWN_BITS = sorted(KeplerQualityFlags.STRINGS.keys())

QUALITY_POLICIES: dict[str, dict[str, Any]] = {
    "default": {
        "name": "KeplerQualityFlags.DEFAULT_BITMASK",
        "bitmask_value": DEFAULT_BITMASK,
        "bitmask_hex": hex(DEFAULT_BITMASK),
    },
    "hard": {
        "name": "KeplerQualityFlags.HARD_BITMASK",
        "bitmask_value": HARD_BITMASK,
        "bitmask_hex": hex(HARD_BITMASK),
    },
}

SIBLING_POLICIES: dict[str, str] = {
    "policyA": "flag_only (keep all windows, unmodified OOT baseline statistics)",
    "policyB": (
        "exclude_core_mask_oot_stats_only (drop core overlaps; mask sibling cadences "
        "ONLY when computing OOT median/sigma; secondary dips remain in CNN input array)"
    ),
    "policyC": (
        "exclude_core_buffer_mask_oot_stats_only (drop core+buffer overlaps; mask sibling "
        "cadences ONLY when computing OOT median/sigma; secondary dips remain in CNN input array)"
    ),
    "policyD": "exclude_any_window_overlap (strict clean: drop any window intersecting a sibling interval)",
}

MATRIX_RUNS: list[tuple[str, str, str]] = [
    ("default_policyA", "default", "policyA"),
    ("default_policyB", "default", "policyB"),
    ("default_policyC", "default", "policyC"),
    ("default_policyD", "default", "policyD"),
    ("hard_policyB", "hard", "policyB"),
]

REMOVAL_KEYS = (
    "removed_nonfinite_time",
    "removed_nonfinite_flux",
    "removed_nonpositive_flux",
    "removed_quality_flag",
    "removed_duplicate_timestamps",
    "removed_positive_outliers",
    "removed_isolated_negative_glitches",
)


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _bit_counts(quality_arr: np.ndarray) -> dict[str, int]:
    q64 = quality_arr.astype(np.int64, copy=False)
    nz = q64[q64 != 0]
    out: dict[str, int] = {}
    if len(nz) == 0:
        return {str(b): 0 for b in KNOWN_BITS}
    for b in KNOWN_BITS:
        out[str(b)] = int(((nz & b) != 0).sum())
    return out


def _overlap_stats(nonfin_t: np.ndarray, quality_arr: np.ndarray, bitmask: int) -> dict[str, int]:
    q_flag = (quality_arr.astype(np.int64, copy=False) & bitmask) != 0
    inter = nonfin_t & q_flag
    union = nonfin_t | q_flag
    return {
        "nonfinite_time_count": int(nonfin_t.sum()),
        "bitmask_flagged_raw_count": int(q_flag.sum()),
        "intersection_nonfinite_time_and_bitmask": int(inter.sum()),
        "union_nonfinite_time_or_bitmask": int(union.sum()),
        "nonfinite_time_only": int((nonfin_t & ~q_flag).sum()),
        "bitmask_flagged_finite_time_only": int((q_flag & ~nonfin_t).sum()),
    }


def _deduplicate_with_quality(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    err_arr: np.ndarray,
    quality_arr: np.ndarray,
    quarter_arr: np.ndarray,
    tol_days: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Collapse exact/near-duplicate sorted timestamps; preserve SAP_QUALITY via bitwise OR."""
    n = len(time_arr)
    if n <= 1:
        return time_arr, flux_arr, err_arr, quality_arr, quarter_arr, 0, 0

    if np.all(np.diff(time_arr) > tol_days):
        return time_arr, flux_arr, err_arr, quality_arr, quarter_arr, 0, 0

    keep_t: list[float] = []
    keep_f: list[float] = []
    keep_e: list[float] = []
    keep_qflag: list[int] = []
    keep_qrtr: list[int] = []
    dup_groups = 0
    surplus_removed = 0

    i = 0
    while i < n:
        j = i + 1
        while j < n and (time_arr[j] - time_arr[i]) <= tol_days:
            j += 1
        if j - i == 1:
            keep_t.append(float(time_arr[i]))
            keep_f.append(float(flux_arr[i]))
            keep_e.append(float(err_arr[i]))
            keep_qflag.append(int(quality_arr[i]))
            keep_qrtr.append(int(quarter_arr[i]))
        else:
            dup_groups += 1
            surplus_removed += (j - i) - 1
            sub_t = time_arr[i:j]
            sub_f = flux_arr[i:j]
            sub_e = err_arr[i:j]
            sub_q = quality_arr[i:j]
            valid_w = np.isfinite(sub_e) & (sub_e > 0)
            if np.all(valid_w):
                w = 1.0 / np.square(sub_e)
                w_sum = float(np.sum(w))
                keep_f.append(float(np.sum(w * sub_f) / w_sum))
                keep_e.append(float(1.0 / math.sqrt(w_sum)))
            else:
                keep_f.append(float(np.median(sub_f)))
                keep_e.append(
                    float(np.nanmedian(sub_e)) if np.any(np.isfinite(sub_e)) else float("nan")
                )
            keep_t.append(float(np.mean(sub_t)))
            # Preserve all quality flags across collapsed rows via bitwise OR.
            keep_qflag.append(int(np.bitwise_or.reduce(sub_q)))
            keep_qrtr.append(int(quarter_arr[i]))
        i = j

    return (
        np.asarray(keep_t, dtype=np.float64),
        np.asarray(keep_f, dtype=np.float64),
        np.asarray(keep_e, dtype=np.float64),
        np.asarray(keep_qflag, dtype=np.int32),
        np.asarray(keep_qrtr, dtype=np.int16),
        dup_groups,
        surplus_removed,
    )


def clean_lightcurve_v2(
    time_bkjd: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    sap_quality: np.ndarray,
    quarter: np.ndarray,
    cfg: dict[str, Any],
    bitmask_value: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    """Mutually exclusive sequential cleaning with exact conservation & overlap diagnostics."""
    n_raw = int(len(time_bkjd))
    q_raw = sap_quality.astype(np.int32, copy=False)

    # Stage 1: nonfinite timestamps.
    nonfin_t = ~np.isfinite(time_bkjd)
    rem_nonfin_t = int(nonfin_t.sum())
    m1 = ~nonfin_t

    # Overlap diagnostics BEFORE sequential removal discards any rows.
    overlap_default = _overlap_stats(nonfin_t, q_raw, DEFAULT_BITMASK)
    overlap_hard = _overlap_stats(nonfin_t, q_raw, HARD_BITMASK)
    bit_raw = _bit_counts(q_raw)

    # Stage 2: surviving Stage 1 & nonfinite flux.
    m2 = m1 & np.isfinite(flux)
    rem_nonfin_f = int((m1 & ~np.isfinite(flux)).sum())

    # Stage 3: surviving Stage 2 & nonpositive flux.
    m3 = m2 & (flux > 0)
    rem_nonpos_f = int((m2 & (flux <= 0)).sum())

    # Per-bit counts entering Stage 4 (quality-flag filter).
    bit_stage3 = _bit_counts(q_raw[m3])

    # Stage 4: surviving Stage 3 & quality bitmask check.
    q_bad = (q_raw.astype(np.int64, copy=False) & int(bitmask_value)) != 0
    m4 = m3 & (~q_bad)
    rem_qflag = int((m3 & q_bad).sum())

    t = time_bkjd[m4].astype(np.float64, copy=True)
    f = flux[m4].astype(np.float64, copy=True)
    e = flux_err[m4].astype(np.float64, copy=True)
    q = q_raw[m4].astype(np.int32, copy=True)
    qr = quarter[m4].astype(np.int16, copy=True)

    # Sanitize invalid flux uncertainties in place WITHOUT removing cadences.
    bad_err = (~np.isfinite(e)) | (e <= 0)
    invalid_err_sanitized = int(bad_err.sum())
    if np.any(bad_err):
        e[bad_err] = np.nan

    # Chronological sort (row-count preserving).
    order = np.argsort(t, kind="mergesort")
    t, f, e, q, qr = t[order], f[order], e[order], q[order], qr[order]

    # Stage 5: duplicate timestamp collapse (preserves quality via bitwise OR).
    t, f, e, q, qr, dup_groups, rem_dup = _deduplicate_with_quality(t, f, e, q, qr)
    cadences_after_dedup = int(len(t))

    # Stages 6 & 7: per-quarter asymmetric outlier removal (identical thresholds to v1).
    keep_mask = np.ones(len(t), dtype=bool)
    pos_sigma_thresh = float(cfg["positive_outlier_sigma"])
    neg_glitch_sigma = float(cfg["isolated_negative_glitch_sigma"])
    neigh_sigma = float(cfg["isolated_neighbor_max_sigma"])
    neigh_max_dt = float(cfg["isolated_neighbor_max_dt_days"])
    rem_pos_out = 0
    rem_iso_neg = 0

    for q_id in np.unique(qr):
        idx = np.flatnonzero(qr == q_id)
        if len(idx) < 20:
            continue
        fq = f[idx]
        tq = t[idx]
        med, sigma = compute_robust_sigma(fq)
        if not (np.isfinite(sigma) and sigma > 0):
            continue

        # Stage 6: positive outliers.
        pos_out = fq > (med + pos_sigma_thresh * sigma)
        rem_pos_out += int(pos_out.sum())
        keep_mask[idx[pos_out]] = False

        # Stage 7: isolated single-cadence downward glitches ONLY.
        deep_neg = np.flatnonzero((fq < (med - neg_glitch_sigma * sigma)) & (~pos_out))
        for local_i in deep_neg:
            if local_i == 0 or local_i == len(idx) - 1:
                continue
            dt_prev = tq[local_i] - tq[local_i - 1]
            dt_next = tq[local_i + 1] - tq[local_i]
            if dt_prev <= neigh_max_dt and dt_next <= neigh_max_dt:
                prev_ok = abs(fq[local_i - 1] - med) <= (neigh_sigma * sigma)
                next_ok = abs(fq[local_i + 1] - med) <= (neigh_sigma * sigma)
                if prev_ok and next_ok:
                    keep_mask[idx[local_i]] = False
                    rem_iso_neg += 1

    t, f, e, q, qr = t[keep_mask], f[keep_mask], e[keep_mask], q[keep_mask], qr[keep_mask]
    n_clean = int(len(t))

    conservation: dict[str, int] = {
        "raw_cadences": n_raw,
        "removed_nonfinite_time": rem_nonfin_t,
        "removed_nonfinite_flux": rem_nonfin_f,
        "removed_nonpositive_flux": rem_nonpos_f,
        "removed_quality_flag": rem_qflag,
        "duplicate_timestamp_groups": dup_groups,
        "removed_duplicate_timestamps": rem_dup,
        "cadences_after_dedup": cadences_after_dedup,
        "removed_positive_outliers": rem_pos_out,
        "removed_isolated_negative_glitches": rem_iso_neg,
        "clean_cadences": n_clean,
    }

    total_removed = sum(conservation[k] for k in REMOVAL_KEYS)
    assert n_raw - total_removed == n_clean, (
        f"Conservation violation: {n_raw} - {total_removed} != {n_clean}"
    )

    diagnostics: dict[str, Any] = {
        "invalid_flux_err_sanitized": invalid_err_sanitized,
        "clean_cadences_with_any_nonzero_quality": int((q != 0).sum()),
        "overlap_nonfinite_time_vs_default_bitmask": overlap_default,
        "overlap_nonfinite_time_vs_hard_bitmask": overlap_hard,
        "quality_bit_counts_raw": bit_raw,
        "quality_bit_counts_stage3_survivors": bit_stage3,
        "quality_bit_counts_clean": _bit_counts(q),
    }

    return (
        {"time_bkjd": t, "flux": f, "flux_err": e, "sap_quality": q, "quarter": qr},
        conservation,
        diagnostics,
    )


def _load_sibling_map(catalog_path: Path) -> dict[int, list[dict[str, Any]]]:
    df = pd.read_csv(catalog_path, comment="#", low_memory=False)
    df["kepid_num"] = pd.to_numeric(df["kepid"], errors="coerce")
    df["kepoi_name"] = df["kepoi_name"].astype(str).str.strip()
    df["koi_disposition"] = df["koi_disposition"].astype(str).str.strip()
    for col in ("koi_period", "koi_time0bk", "koi_duration", "koi_depth"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    sib_map: dict[int, list[dict[str, Any]]] = {}
    valid = df.loc[df["kepid_num"].notna() & (df["kepid_num"] > 0)]
    for kepid, grp in valid.groupby("kepid_num"):
        sib_map[int(kepid)] = grp.to_dict("records")
    return sib_map


def analyze_sibling_contamination(
    t_win: np.ndarray,
    t_center: float,
    duration_days: float,
    half_width: float,
    self_koi: str,
    self_disp: str,
    siblings: list[dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray]:
    """Identify full sibling transit intervals overlapping [t_center-hw, t_center+hw].

    Returns (contamination_metadata, sibling_cadence_mask_in_t_win).
    The target KOI's own transit core (|t - t_center| <= 0.5 * duration_days) is
    never marked for masking inside sibling_cadence_mask_in_t_win.
    """
    win_lo, win_hi = t_center - half_width, t_center + half_width
    core_lo, core_hi = t_center - 0.5 * duration_days, t_center + 0.5 * duration_days
    buf_lo, buf_hi = t_center - 0.75 * duration_days, t_center + 0.75 * duration_days

    sib_cad_mask = np.zeros(len(t_win), dtype=bool)
    core_overlap = False
    buf_overlap = False
    oot_overlap = False
    any_overlap = False
    mid_in_win = False
    ephem_missing = False

    overlap_names: set[str] = set()
    overlap_disps: set[str] = set()
    same_disp = False
    diff_disp = False

    for s in siblings:
        skoi = str(s["kepoi_name"]).strip()
        if skoi == self_koi:
            continue
        sdisp = str(s["koi_disposition"]).strip()
        sp_d = s["koi_period"]
        st0 = s["koi_time0bk"]
        sd_h = s["koi_duration"]
        if not (np.isfinite(sp_d) and sp_d > 0 and np.isfinite(st0) and np.isfinite(sd_h) and sd_h > 0):
            ephem_missing = True
            continue

        shw = 0.5 * (float(sd_h) / 24.0)
        n_start = math.floor((win_lo - shw - float(st0)) / float(sp_d))
        n_end = math.ceil((win_hi + shw - float(st0)) / float(sp_d))
        for n in range(n_start, n_end + 1):
            s_mid = float(st0) + n * float(sp_d)
            s_lo, s_hi = s_mid - shw, s_mid + shw
            if s_hi >= win_lo and s_lo <= win_hi:
                any_overlap = True
                overlap_names.add(skoi)
                overlap_disps.add(sdisp)
                if sdisp == self_disp:
                    same_disp = True
                else:
                    diff_disp = True

                if win_lo <= s_mid <= win_hi:
                    mid_in_win = True
                if s_hi >= core_lo and s_lo <= core_hi:
                    core_overlap = True
                if (s_hi >= buf_lo and s_lo < core_lo) or (s_hi > core_hi and s_lo <= buf_hi):
                    buf_overlap = True
                if (s_hi >= win_lo and s_lo < buf_lo) or (s_hi > buf_hi and s_lo <= win_hi):
                    oot_overlap = True

                sib_cad_mask |= (t_win >= s_lo) & (t_win <= s_hi)

    # Hard invariant: NEVER mask any cadence inside the target KOI's own transit core.
    target_core_mask = np.abs(t_win - t_center) <= (0.5 * duration_days)
    sib_cad_mask &= (~target_core_mask)

    meta = {
        "has_sibling_any_overlap": any_overlap,
        "sibling_core_overlap": core_overlap,
        "sibling_buffer_overlap": buf_overlap,
        "sibling_oot_overlap": oot_overlap,
        "sibling_midpoint_in_window": mid_in_win,
        "sibling_overlap_names": "|".join(sorted(overlap_names)),
        "sibling_overlap_dispositions": "|".join(sorted(overlap_disps)),
        "sibling_same_disp": same_disp,
        "sibling_diff_disp": diff_disp,
        "sibling_ephemeris_missing": ephem_missing,
    }
    return meta, sib_cad_mask


def build_cnn_window_v2(
    t_win: np.ndarray,
    f_win: np.ndarray,
    q_win: np.ndarray,
    t_center: float,
    duration_days: float,
    half_width: float,
    cfg: dict[str, Any],
    sibling_mask_in_win: np.ndarray,
    sibling_meta: dict[str, Any],
    sibling_policy: str,
) -> tuple[np.ndarray, dict[str, Any]] | tuple[None, str]:
    """Validate, locally normalize (respecting sibling policy), and resample one window."""
    if sibling_policy == "policyB" and sibling_meta["sibling_core_overlap"]:
        return None, "sibling_core_overlap"
    if sibling_policy == "policyC" and (
        sibling_meta["sibling_core_overlap"] or sibling_meta["sibling_buffer_overlap"]
    ):
        return None, "sibling_core_or_buffer_overlap"
    if sibling_policy == "policyD" and sibling_meta["has_sibling_any_overlap"]:
        return None, "sibling_any_window_overlap"

    if len(t_win) < int(cfg["min_window_total_cadences"]):
        return None, "too_few_cadences"

    max_edge_gap = float(cfg["max_edge_gap_days"])
    if (t_win[0] - (t_center - half_width)) > max_edge_gap:
        return None, "left_edge_gap"
    if ((t_center + half_width) - t_win[-1]) > max_edge_gap:
        return None, "right_edge_gap"

    max_gap = float(np.max(np.diff(t_win))) if len(t_win) > 1 else half_width * 2.0
    if max_gap > float(cfg["max_internal_gap_days"]):
        return None, "internal_gap"

    expected_total = (2.0 * half_width) / KEPLER_LC_CADENCE_DAYS
    coverage_frac = len(t_win) / max(expected_total, 1.0)
    if coverage_frac < float(cfg["min_window_coverage_frac"]):
        return None, "low_window_coverage"

    rel_t = t_win - t_center
    in_transit_mask = np.abs(rel_t) <= (0.5 * duration_days)
    in_transit_count = int(in_transit_mask.sum())
    expected_in_transit = max(duration_days / KEPLER_LC_CADENCE_DAYS, 1.0)
    in_transit_cov = in_transit_count / expected_in_transit
    if (
        in_transit_count < int(cfg["min_in_transit_cadences"])
        or in_transit_cov < float(cfg["min_in_transit_coverage_frac"])
    ):
        return None, "low_in_transit_coverage"

    # Out-of-transit baseline calculation (mask sibling cadences in stats ONLY for Policy B/C).
    mask_oot_siblings = sibling_policy in {"policyB", "policyC"}
    oot_base = np.abs(rel_t) > (float(cfg["oot_exclusion_durations"]) * duration_days)
    oot_excl_sib = int((oot_base & sibling_mask_in_win).sum()) if mask_oot_siblings else 0
    oot_mask = (oot_base & (~sibling_mask_in_win)) if mask_oot_siblings else oot_base
    fallback_used = False

    min_oot = int(cfg["min_oot_cadences"])
    if int(oot_mask.sum()) < min_oot:
        fallback_used = True
        oot_base_fb = np.abs(rel_t) > (float(cfg["oot_fallback_exclusion_durations"]) * duration_days)
        oot_excl_sib = int((oot_base_fb & sibling_mask_in_win).sum()) if mask_oot_siblings else 0
        oot_mask = (oot_base_fb & (~sibling_mask_in_win)) if mask_oot_siblings else oot_base_fb
    if int(oot_mask.sum()) < min_oot:
        return None, "insufficient_oot_baseline"

    oot_median, oot_sigma = compute_robust_sigma(f_win[oot_mask])
    if not (np.isfinite(oot_median) and oot_median > 0):
        return None, "invalid_oot_median"

    rel_flux = (f_win / oot_median) - 1.0
    rel_sigma = (
        (oot_sigma / oot_median)
        if (np.isfinite(oot_sigma) and oot_sigma > 0)
        else float(np.std(rel_flux[oot_mask]))
    )
    if not np.isfinite(rel_sigma) or rel_sigma <= 0:
        rel_sigma = 1e-6

    in_transit_rel = rel_flux[in_transit_mask]
    dip_p05 = float(np.percentile(in_transit_rel, 5))
    depth_ppm_measured = float(max(0.0, -np.median(in_transit_rel))) * 1e6

    # Note: Secondary sibling dips in OOT remain in f_win/rel_flux (NOT interpolated over).
    num_bins = int(cfg["fixed_length_bins"])
    grid = np.linspace(-half_width, +half_width, num_bins, dtype=np.float64)
    grid_rel_flux = np.interp(grid, rel_t, rel_flux)

    shape_scale = max(abs(dip_p05), 3.0 * rel_sigma, 1e-6)
    ch0 = np.clip(
        grid_rel_flux / shape_scale,
        -float(cfg["shape_clip_abs"]),
        float(cfg["shape_clip_abs"]),
    )
    log_scale = float(cfg["log_depth_scale_factor"])
    log_div = float(cfg["log_depth_divisor"])
    ch1 = np.sign(grid_rel_flux) * np.log1p(np.abs(grid_rel_flux) * log_scale) / log_div

    window = np.stack([ch0, ch1], axis=0).astype(np.float32)
    if not np.all(np.isfinite(window)):
        return None, "nonfinite_output"

    q_core = q_win[in_transit_mask].astype(np.int64, copy=False)
    q_w64 = q_win.astype(np.int64, copy=False)

    metrics = {
        "observed_cadences": int(len(t_win)),
        "expected_cadences": round(float(expected_total), 1),
        "coverage_frac": round(float(coverage_frac), 4),
        "in_transit_cadences": in_transit_count,
        "in_transit_coverage_frac": round(float(in_transit_cov), 4),
        "oot_cadences": int(oot_mask.sum()),
        "oot_fallback_055_used": fallback_used,
        "max_internal_gap_days": round(float(max_gap), 5),
        "oot_median_flux": float(oot_median),
        "oot_rel_sigma": float(rel_sigma),
        "measured_dip_ppm": round(depth_ppm_measured, 2),
        "shape_norm_scale": float(shape_scale),
        "window_half_width_days": round(float(half_width), 5),
        "sibling_oot_cadences_excluded_from_baseline": oot_excl_sib,
        "win_nonzero_quality_cadences": int((q_w64 != 0).sum()),
        "core_nonzero_quality_cadences": int((q_core != 0).sum()),
        "core_bit128_cadences": int(((q_core & 128) != 0).sum()),
        "core_bit8192_cadences": int(((q_core & 8192) != 0).sum()),
        "core_rolling_band_cadences": int(((q_core & (131072 | 262144)) != 0).sum()),
    }
    return window, metrics


def run_one_matrix_config(
    run_name: str,
    quality_policy: str,
    sibling_policy: str,
    manifest_df: pd.DataFrame,
    split_lookup: dict[int, str],
    sib_map: dict[int, list[dict[str, Any]]],
    cleaning_cache: dict[tuple[str, int], tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    qp = QUALITY_POLICIES[quality_policy]
    bitmask_val = int(qp["bitmask_value"])
    cfg = dict(DEFAULT_CONFIG)
    cfg["quality_bitmask_name"] = qp["name"]
    cfg["quality_bitmask_value"] = bitmask_val
    cfg["sibling_policy"] = sibling_policy
    cfg["sibling_policy_description"] = SIBLING_POLICIES[sibling_policy]

    out_dir = OUTPUT_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    all_windows: list[np.ndarray] = []
    all_labels: list[int] = []
    all_meta_rows: list[dict[str, Any]] = []

    rejected_targets: list[dict[str, Any]] = []
    target_reports: list[dict[str, Any]] = []
    window_rej_reasons: dict[str, int] = {}

    conservation_totals: dict[str, int] = {
        "raw_cadences": 0,
        "removed_nonfinite_time": 0,
        "removed_nonfinite_flux": 0,
        "removed_nonpositive_flux": 0,
        "removed_quality_flag": 0,
        "duplicate_timestamp_groups": 0,
        "removed_duplicate_timestamps": 0,
        "cadences_after_dedup": 0,
        "removed_positive_outliers": 0,
        "removed_isolated_negative_glitches": 0,
        "clean_cadences": 0,
    }
    invalid_err_total = 0
    clean_nz_q_total = 0
    overlap_def_tot = {k: 0 for k in _overlap_stats(np.zeros(0, bool), np.zeros(0, np.int32), DEFAULT_BITMASK)}
    overlap_hard_tot = {k: 0 for k in overlap_def_tot}
    bit_raw_tot = {str(b): 0 for b in KNOWN_BITS}
    bit_stage3_tot = {str(b): 0 for b in KNOWN_BITS}
    bit_clean_tot = {str(b): 0 for b in KNOWN_BITS}

    for _, row in manifest_df.iterrows():
        kepid = int(row["kepid"])
        kepoi = str(row["kepoi_name"]).strip()
        disp = str(row["koi_disposition"]).strip()
        label = int(LABEL_MAP[disp])
        split_name = split_lookup[kepid]

        meta_path = PROJECT_ROOT / str(row["meta_file"])
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        cache_key = (quality_policy, kepid)
        if cache_key not in cleaning_cache:
            npz_path = PROJECT_ROOT / str(row["npz_file"])
            with np.load(npz_path) as data:
                cleaning_cache[cache_key] = clean_lightcurve_v2(
                    data["time_bkjd"],
                    data["pdcsap_flux"],
                    data["pdcsap_flux_err"],
                    data["sap_quality"],
                    data["quarter"],
                    cfg,
                    bitmask_val,
                )

        cleaned, cons, diag = cleaning_cache[cache_key]
        for k in conservation_totals:
            conservation_totals[k] += cons[k]
        invalid_err_total += int(diag["invalid_flux_err_sanitized"])
        clean_nz_q_total += int(diag["clean_cadences_with_any_nonzero_quality"])
        for k in overlap_def_tot:
            overlap_def_tot[k] += int(diag["overlap_nonfinite_time_vs_default_bitmask"][k])
            overlap_hard_tot[k] += int(diag["overlap_nonfinite_time_vs_hard_bitmask"][k])
        for bk in bit_raw_tot:
            bit_raw_tot[bk] += int(diag["quality_bit_counts_raw"][bk])
            bit_stage3_tot[bk] += int(diag["quality_bit_counts_stage3_survivors"][bk])
            bit_clean_tot[bk] += int(diag["quality_bit_counts_clean"][bk])

        t_clean = cleaned["time_bkjd"]
        f_clean = cleaned["flux"]
        q_clean = cleaned["sap_quality"]

        if split_name == "excluded_geometry":
            rejected_targets.append(
                {
                    "kepid": kepid,
                    "kepoi_name": kepoi,
                    "disposition": disp,
                    "reason": "locked_excluded_in_v1_split_reference (window_geometry_invalid_for_period_duration)",
                }
            )
            continue

        if len(t_clean) < int(cfg["min_clean_cadences_per_target"]):
            rejected_targets.append(
                {
                    "kepid": kepid,
                    "kepoi_name": kepoi,
                    "disposition": disp,
                    "reason": f"insufficient_clean_cadences ({len(t_clean)})",
                }
            )
            continue

        period = float(meta["koi_period"])
        epoch_bkjd = float(meta["koi_time0bk"])
        duration_hr = float(meta["koi_duration"])
        depth_ppm_cat = float(meta["koi_depth"])
        duration_days = duration_hr / 24.0

        half_width = compute_window_half_width(period, duration_hr, cfg)
        if half_width is None:
            rejected_targets.append(
                {
                    "kepid": kepid,
                    "kepoi_name": kepoi,
                    "disposition": disp,
                    "reason": "window_geometry_invalid_for_period_duration",
                }
            )
            continue

        predicted = compute_predicted_transits(
            float(t_clean[0]), float(t_clean[-1]), epoch_bkjd, period
        )
        siblings = sib_map.get(kepid, [])
        usable_candidates: list[tuple[np.ndarray, dict[str, Any]]] = []
        target_rej: dict[str, int] = {}

        for epoch_idx, t_center in predicted:
            lo = int(np.searchsorted(t_clean, t_center - half_width, side="left"))
            hi = int(np.searchsorted(t_clean, t_center + half_width, side="right"))
            t_win = t_clean[lo:hi]
            f_win = f_clean[lo:hi]
            q_win = q_clean[lo:hi]

            sib_meta, sib_mask = analyze_sibling_contamination(
                t_win, t_center, duration_days, half_width, kepoi, disp, siblings
            )
            win, info = build_cnn_window_v2(
                t_win, f_win, q_win, t_center, duration_days, half_width,
                cfg, sib_mask, sib_meta, sibling_policy,
            )
            if win is None:
                reason = str(info)
                target_rej[reason] = target_rej.get(reason, 0) + 1
                window_rej_reasons[reason] = window_rej_reasons.get(reason, 0) + 1
                continue

            mrow = {
                "kepid": kepid,
                "kepoi_name": kepoi,
                "koi_disposition": disp,
                "label": label,
                "split": split_name,
                "epoch_index": int(epoch_idx),
                "transit_midpoint_bkjd": round(float(t_center), 6),
                "koi_period_days": period,
                "koi_time0bk": epoch_bkjd,
                "koi_duration_hours": duration_hr,
                "koi_depth_ppm_catalog": depth_ppm_cat,
                "kois_on_target_count": int(meta.get("kois_on_target_count", 1)),
                "all_dispositions_on_target": str(meta.get("all_dispositions_on_target", disp)),
                **info,
                **sib_meta,
            }
            usable_candidates.append((win, mrow))

        if not usable_candidates:
            rejected_targets.append(
                {
                    "kepid": kepid,
                    "kepoi_name": kepoi,
                    "disposition": disp,
                    "reason": f"zero_usable_transit_windows (predicted={len(predicted)}, reasons={target_rej})",
                }
            )
            continue

        max_w = int(cfg["max_windows_per_target"])
        if len(usable_candidates) > max_w:
            pick_idx = np.linspace(0, len(usable_candidates) - 1, max_w, dtype=int)
            selected = [usable_candidates[i] for i in pick_idx]
        else:
            selected = usable_candidates

        for win, mrow in selected:
            all_windows.append(win)
            all_labels.append(label)
            all_meta_rows.append(mrow)

        target_reports.append(
            {
                "kepid": kepid,
                "kepoi_name": kepoi,
                "disposition": disp,
                "split": split_name,
                "conservation": cons,
                "invalid_flux_err_sanitized": int(diag["invalid_flux_err_sanitized"]),
                "clean_cadences_with_any_nonzero_quality": int(diag["clean_cadences_with_any_nonzero_quality"]),
                "predicted_transits": len(predicted),
                "usable_windows": len(usable_candidates),
                "selected_windows": len(selected),
                "window_rejections": target_rej,
            }
        )

    # Global exact conservation check.
    global_removed = sum(conservation_totals[k] for k in REMOVAL_KEYS)
    assert conservation_totals["raw_cadences"] - global_removed == conservation_totals["clean_cadences"]

    X_all = np.stack(all_windows, axis=0).astype(np.float32)
    y_all = np.asarray(all_labels, dtype=np.int64)
    meta_df = pd.DataFrame(all_meta_rows)

    split_stats: dict[str, Any] = {}
    split_kepids: dict[str, set[int]] = {}
    output_hashes: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        mask = (meta_df["split"] == split_name).to_numpy()
        X_s = X_all[mask]
        y_s = y_all[mask]
        m_s = meta_df.loc[mask].reset_index(drop=True)

        x_path = out_dir / f"X_{split_name}.npy"
        y_path = out_dir / f"y_{split_name}.npy"
        m_path = out_dir / f"{split_name}_metadata.csv"
        np.save(x_path, X_s)
        np.save(y_path, y_s)
        m_s.to_csv(m_path, index=False)
        output_hashes[x_path.name] = _sha256_upper(x_path)
        output_hashes[y_path.name] = _sha256_upper(y_path)

        u_ids = set(m_s["kepid"].astype(int).tolist())
        split_kepids[split_name] = u_ids
        t_cls = m_s[["kepid", "label"]].drop_duplicates()["label"].value_counts().to_dict()
        split_stats[split_name] = {
            "unique_targets": len(u_ids),
            "targets_confirmed": int(t_cls.get(1, 0)),
            "targets_false_positive": int(t_cls.get(0, 0)),
            "total_windows": int(len(y_s)),
            "windows_confirmed": int((y_s == 1).sum()),
            "windows_false_positive": int((y_s == 0).sum()),
            "X_shape": list(X_s.shape),
        }

    # Verify zero cross-split leakage.
    ov_tv = len(split_kepids["train"] & split_kepids["val"])
    ov_tt = len(split_kepids["train"] & split_kepids["test"])
    ov_vt = len(split_kepids["val"] & split_kepids["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0

    report = {
        "schema_version": "2.0",
        "track": "Track A",
        "stage": "Stage 3 - Scientific Preprocessing v2",
        "run_name": run_name,
        "quality_policy": quality_policy,
        "quality_bitmask_name": qp["name"],
        "quality_bitmask_value": bitmask_val,
        "quality_bitmask_hex": qp["bitmask_hex"],
        "sibling_policy": sibling_policy,
        "sibling_policy_description": SIBLING_POLICIES[sibling_policy],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets_total": int(len(manifest_df)),
        "targets_processed_usable": int(len(target_reports)),
        "targets_rejected": int(len(rejected_targets)),
        "rejected_targets": rejected_targets,
        "conservation_equation": (
            "raw_cadences - (removed_nonfinite_time + removed_nonfinite_flux + "
            "removed_nonpositive_flux + removed_quality_flag + removed_duplicate_timestamps + "
            "removed_positive_outliers + removed_isolated_negative_glitches) == clean_cadences"
        ),
        "conservation_exact_passed": True,
        "conservation_totals": conservation_totals,
        "diagnostics": {
            "invalid_flux_err_sanitized": invalid_err_total,
            "clean_cadences_with_any_nonzero_quality": clean_nz_q_total,
            "overlap_nonfinite_time_vs_default_bitmask": overlap_def_tot,
            "overlap_nonfinite_time_vs_hard_bitmask": overlap_hard_tot,
            "quality_bit_counts_raw": bit_raw_tot,
            "quality_bit_counts_stage3_survivors": bit_stage3_tot,
            "quality_bit_counts_clean": bit_clean_tot,
        },
        "total_extracted_windows": int(len(y_all)),
        "total_windows_confirmed": int((y_all == 1).sum()),
        "total_windows_false_positive": int((y_all == 0).sum()),
        "windows_with_sibling_any_overlap": int(meta_df["has_sibling_any_overlap"].sum()),
        "windows_with_sibling_core_overlap": int(meta_df["sibling_core_overlap"].sum()),
        "windows_with_sibling_buffer_overlap": int(meta_df["sibling_buffer_overlap"].sum()),
        "windows_with_sibling_oot_overlap": int(meta_df["sibling_oot_overlap"].sum()),
        "windows_with_sibling_oot_baseline_masked": int((meta_df["sibling_oot_cadences_excluded_from_baseline"] > 0).sum()),
        "windows_with_oot_fallback_055": int(meta_df["oot_fallback_055_used"].sum()),
        "windows_with_nonzero_quality": int((meta_df["win_nonzero_quality_cadences"] > 0).sum()),
        "windows_with_core_nonzero_quality": int((meta_df["core_nonzero_quality_cadences"] > 0).sum()),
        "window_rejection_reasons": dict(sorted(window_rej_reasons.items(), key=lambda x: -x[1])),
        "splits": split_stats,
        "leakage_check": {
            "train_val_kepid_overlap": ov_tv,
            "train_test_kepid_overlap": ov_tt,
            "val_test_kepid_overlap": ov_vt,
            "passed": True,
        },
        "output_hashes_sha256": output_hashes,
        "target_summary": target_reports,
    }
    (out_dir / "preprocessing_config_v2.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "preprocessing_report_v2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track A v2 Stage 3 preprocessing matrix.")
    parser.add_argument(
        "--runs",
        nargs="*",
        default=[r[0] for r in MATRIX_RUNS],
        help="Subset of matrix run names to execute.",
    )
    args = parser.parse_args()

    split_ref = json.loads(STAGE1_SPLIT_REF_PATH.read_text(encoding="utf-8"))
    split_lookup: dict[int, str] = {}
    for k in split_ref["train_kepids"]:
        split_lookup[int(k)] = "train"
    for k in split_ref["val_kepids"]:
        split_lookup[int(k)] = "val"
    for k in split_ref["test_kepids"]:
        split_lookup[int(k)] = "test"
    for ex in split_ref["excluded"]:
        split_lookup[int(ex["kepid"])] = "excluded_geometry"

    manifest_df = pd.read_csv(STAGE2_MANIFEST_PATH)
    sib_map = _load_sibling_map(CATALOG_PATH)
    cleaning_cache: dict[tuple[str, int], tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]] = {}

    selected_runs = [r for r in MATRIX_RUNS if r[0] in set(args.runs)]
    if not selected_runs:
        print("[FAIL] No valid matrix runs selected.")
        return 1

    print("=" * 72, flush=True)
    print("TRACK A v2 STAGE 3 — SCIENTIFIC PREPROCESSING MATRIX", flush=True)
    print("=" * 72, flush=True)

    matrix_summary: dict[str, Any] = {
        "schema_version": "2.0",
        "track": "Track A",
        "stage": "Stage 3 - Matrix Summary",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": {},
    }

    for run_name, qpol, spol in selected_runs:
        rep = run_one_matrix_config(
            run_name, qpol, spol, manifest_df, split_lookup, sib_map, cleaning_cache
        )
        c = rep["conservation_totals"]
        print(
            f"[{run_name:<16}] targets={rep['targets_processed_usable']:>2}/100 | "
            f"win={rep['total_extracted_windows']:>4} "
            f"(C={rep['total_windows_confirmed']:>4}, FP={rep['total_windows_false_positive']:>3}) | "
            f"clean={c['clean_cadences']:,} | q_rem={c['removed_quality_flag']:,} | "
            f"sib_any={rep['windows_with_sibling_any_overlap']:>3} "
            f"core={rep['windows_with_sibling_core_overlap']:>2} "
            f"oot_masked={rep['windows_with_sibling_oot_baseline_masked']:>3}",
            flush=True,
        )
        matrix_summary["runs"][run_name] = {
            "quality_policy": qpol,
            "quality_bitmask_value": rep["quality_bitmask_value"],
            "sibling_policy": spol,
            "targets_usable": rep["targets_processed_usable"],
            "targets_rejected": rep["targets_rejected"],
            "conservation_exact_passed": rep["conservation_exact_passed"],
            "conservation_totals": rep["conservation_totals"],
            "invalid_flux_err_sanitized": rep["diagnostics"]["invalid_flux_err_sanitized"],
            "clean_cadences_with_any_nonzero_quality": rep["diagnostics"]["clean_cadences_with_any_nonzero_quality"],
            "total_windows": rep["total_extracted_windows"],
            "windows_confirmed": rep["total_windows_confirmed"],
            "windows_false_positive": rep["total_windows_false_positive"],
            "windows_with_sibling_any_overlap": rep["windows_with_sibling_any_overlap"],
            "windows_with_sibling_core_overlap": rep["windows_with_sibling_core_overlap"],
            "windows_with_sibling_buffer_overlap": rep["windows_with_sibling_buffer_overlap"],
            "windows_with_sibling_oot_overlap": rep["windows_with_sibling_oot_overlap"],
            "windows_with_sibling_oot_baseline_masked": rep["windows_with_sibling_oot_baseline_masked"],
            "windows_with_oot_fallback_055": rep["windows_with_oot_fallback_055"],
            "windows_with_nonzero_quality": rep["windows_with_nonzero_quality"],
            "windows_with_core_nonzero_quality": rep["windows_with_core_nonzero_quality"],
            "splits": rep["splits"],
        }

    # Include NaN-TIME vs quality-bitmask overlap summary once (identical across all runs).
    first_rep = json.loads(
        (OUTPUT_ROOT / selected_runs[0][0] / "preprocessing_report_v2.json").read_text(encoding="utf-8")
    )
    matrix_summary["overlap_diagnostics_all_100_targets"] = {
        "nonfinite_time_vs_default_bitmask": first_rep["diagnostics"]["overlap_nonfinite_time_vs_default_bitmask"],
        "nonfinite_time_vs_hard_bitmask": first_rep["diagnostics"]["overlap_nonfinite_time_vs_hard_bitmask"],
    }

    summary_path = OUTPUT_ROOT / "trackA_stage3_matrix_summary.json"
    summary_path.write_text(json.dumps(matrix_summary, indent=2), encoding="utf-8")
    print("-" * 72, flush=True)
    print(f"Saved matrix summary to: {summary_path}", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
