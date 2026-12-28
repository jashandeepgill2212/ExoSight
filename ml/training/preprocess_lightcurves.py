"""Scientific preprocessing pipeline for NASA Kepler KOI light curves (Phase 4).

Pipeline stages:
1. Load raw unmodified NPZ light curves & JSON metadata sidecars (BKJD time system).
2. Scientific cleaning:
   - Remove non-finite timestamps and flux values.
   - Remove zero/negative flux values.
   - Apply NASA/Lightkurve KeplerQualityFlags.DEFAULT_BITMASK (1130799).
   - Handle invalid/non-positive flux uncertainties transparently.
   - Sort chronologically and deduplicate exact duplicate timestamps (inverse-variance).
   - Robust asymmetric outlier removal per quarter using MAD:
     * Removes strong positive upward spikes (> median + 5 * sigma_mad).
     * Never globally clips negative excursions so genuine transit dips are preserved.
     * Removes only isolated single-cadence downward glitches (> 10 * sigma_mad while
       both immediate neighboring cadences within 0.05 days stay within 3 * sigma_mad).
3. Transit-centered window extraction using KOI ephemeris:
   - Predicted transit midpoints: t_n = koi_time0bk + n * koi_period (strictly in BKJD).
   - Half-width: min(max(4 * T_dur, 0.20 d), 0.48 * P), requiring >= 1.5 * T_dur.
   - Strict gap & coverage validation (never interpolates across large data gaps).
   - Local out-of-transit baseline normalization (|t - t_n| > 0.75 * T_dur).
   - Even chronological subsampling capped at max_windows_per_target (default 25) so
     short-period stars cannot dominate the dataset.
4. Fixed-length CNN representation:
   - Resampled onto L = 101 evenly spaced grid points across [-half_width, +half_width]
     (index 50 is exact predicted midpoint t_n) strictly inside gap-free intervals.
   - Shape: (N, 2, 101), float32:
     * Channel 0: local shape-normalized relative flux (baseline 0, dip toward -1),
       scaled by max(|in_transit_p05|, 3 * oot_sigma_mad, 1e-6), clipped to [-3, 3].
     * Channel 1: signed log relative flux, sign(r) * log1p(|r| * 1e4) / 10.0,
       preserving transit depth order-of-magnitude across Earths to eclipsing binaries.
5. Binary pilot labeling:
   - CONFIRMED = 1, FALSE POSITIVE = 0 (original NASA disposition preserved in metadata).
   - CANDIDATE objects are strictly excluded.
6. Target-grouped stratified splitting (70% / 15% / 15% by unique kepid):
   - Every window from the same Kepler star stays strictly inside ONE split.
7. Saves aligned arrays, metadata CSVs, config JSON, and full report JSON under
   data/processed/. Raw NASA files under data/raw/ are never modified.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")
from lightkurve.utils import KeplerQualityFlags  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "lightcurve_download_manifest.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

LABEL_MAP = {
    "CONFIRMED": 1,
    "FALSE POSITIVE": 0,
}

# Kepler long-cadence nominal interval is ~29.424 minutes (~0.0204336 days).
KEPLER_LC_CADENCE_DAYS = 29.424 / (24.0 * 60.0)
MAD_TO_SIGMA = 1.4826

DEFAULT_CONFIG: dict[str, Any] = {
    "random_seed": 42,
    "time_system": "bkjd (BJD - 2454833.0)",
    "flux_column": "pdcsap_flux",
    "quality_bitmask_name": "KeplerQualityFlags.DEFAULT_BITMASK",
    "quality_bitmask_value": int(KeplerQualityFlags.DEFAULT_BITMASK),
    "positive_outlier_sigma": 5.0,
    "isolated_negative_glitch_sigma": 10.0,
    "isolated_neighbor_max_sigma": 3.0,
    "isolated_neighbor_max_dt_days": 0.05,
    "min_clean_cadences_per_target": 500,
    "window_half_width_durations": 4.0,
    "min_window_half_width_days": 0.20,
    "max_window_half_width_period_frac": 0.48,
    "min_required_half_width_durations": 1.5,
    "oot_exclusion_durations": 0.75,
    "oot_fallback_exclusion_durations": 0.55,
    "min_oot_cadences": 8,
    "min_in_transit_cadences": 2,
    "min_in_transit_coverage_frac": 0.50,
    "min_window_coverage_frac": 0.70,
    "min_window_total_cadences": 10,
    "max_internal_gap_days": 0.12,
    "max_edge_gap_days": 0.10,
    "max_windows_per_target": 25,
    "fixed_length_bins": 101,
    "channels": [
        "ch0_shape_normalized_flux",
        "ch1_signed_log_relative_flux",
    ],
    "shape_clip_abs": 3.0,
    "log_depth_scale_factor": 1e4,
    "log_depth_divisor": 10.0,
    "label_map": LABEL_MAP,
    "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
}


def compute_robust_sigma(values: np.ndarray) -> tuple[float, float]:
    """Return (median, MAD-based sigma estimate) for finite values."""
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    sigma = MAD_TO_SIGMA * mad
    return med, sigma


def deduplicate_timestamps(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    err_arr: np.ndarray,
    quarter_arr: np.ndarray,
    tol_days: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Collapse exact/near-duplicate sorted timestamps using inverse-variance weights."""
    n = len(time_arr)
    if n <= 1:
        return time_arr, flux_arr, err_arr, quarter_arr, 0

    diffs = np.diff(time_arr)
    if np.all(diffs > tol_days):
        return time_arr, flux_arr, err_arr, quarter_arr, 0

    # Group consecutive timestamps within tol_days.
    keep_t: list[float] = []
    keep_f: list[float] = []
    keep_e: list[float] = []
    keep_q: list[int] = []
    removed = 0

    i = 0
    while i < n:
        j = i + 1
        while j < n and (time_arr[j] - time_arr[i]) <= tol_days:
            j += 1
        if j - i == 1:
            keep_t.append(float(time_arr[i]))
            keep_f.append(float(flux_arr[i]))
            keep_e.append(float(err_arr[i]))
            keep_q.append(int(quarter_arr[i]))
        else:
            removed += (j - i) - 1
            sub_t = time_arr[i:j]
            sub_f = flux_arr[i:j]
            sub_e = err_arr[i:j]
            valid_w = np.isfinite(sub_e) & (sub_e > 0)
            if np.all(valid_w):
                w = 1.0 / np.square(sub_e)
                w_sum = float(np.sum(w))
                keep_f.append(float(np.sum(w * sub_f) / w_sum))
                keep_e.append(float(1.0 / math.sqrt(w_sum)))
            else:
                keep_f.append(float(np.median(sub_f)))
                keep_e.append(float(np.nanmedian(sub_e)) if np.any(np.isfinite(sub_e)) else float("nan"))
            keep_t.append(float(np.mean(sub_t)))
            keep_q.append(int(quarter_arr[i]))
        i = j

    return (
        np.asarray(keep_t, dtype=np.float64),
        np.asarray(keep_f, dtype=np.float64),
        np.asarray(keep_e, dtype=np.float64),
        np.asarray(keep_q, dtype=np.int16),
        removed,
    )


def clean_lightcurve(
    time_bkjd: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    quality: np.ndarray,
    quarter: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Apply documented scientific cleaning without deleting genuine transit dips."""
    counts: dict[str, int] = {
        "raw_cadences": int(len(time_bkjd)),
        "removed_nonfinite_time": 0,
        "removed_nonfinite_flux": 0,
        "removed_nonpositive_flux": 0,
        "removed_quality_flag": 0,
        "invalid_flux_err_flagged": 0,
        "removed_duplicate_timestamps": 0,
        "removed_positive_outliers": 0,
        "removed_isolated_negative_glitches": 0,
        "clean_cadences": 0,
    }

    # 1. Remove non-finite timestamps.
    finite_t = np.isfinite(time_bkjd)
    counts["removed_nonfinite_time"] = int((~finite_t).sum())

    # 2. Remove non-finite flux values (among finite timestamps).
    finite_f = finite_t & np.isfinite(flux)
    counts["removed_nonfinite_flux"] = int((finite_t & ~np.isfinite(flux)).sum())

    # 3. Remove zero/negative flux values (unphysical stellar brightness).
    pos_f = finite_f & (flux > 0)
    counts["removed_nonpositive_flux"] = int((finite_f & (flux <= 0)).sum())

    # 4. Apply NASA/Lightkurve Kepler quality flag bitmask.
    bitmask = int(cfg["quality_bitmask_value"])
    good_q = pos_f & ((quality & bitmask) == 0)
    counts["removed_quality_flag"] = int((pos_f & ((quality & bitmask) != 0)).sum())

    t = time_bkjd[good_q].astype(np.float64)
    f = flux[good_q].astype(np.float64)
    e = flux_err[good_q].astype(np.float64)
    q = quarter[good_q].astype(np.int16)

    # 5. Track and sanitize invalid/non-positive flux uncertainties without dropping valid flux.
    bad_err = (~np.isfinite(e)) | (e <= 0)
    counts["invalid_flux_err_flagged"] = int(bad_err.sum())
    if np.any(bad_err):
        e = e.copy()
        e[bad_err] = np.nan

    # 6. Sort strictly chronologically by BKJD.
    order = np.argsort(t, kind="mergesort")
    t, f, e, q = t[order], f[order], e[order], q[order]

    # 7. Deduplicate timestamps if present.
    t, f, e, q, dup_removed = deduplicate_timestamps(t, f, e, q)
    counts["removed_duplicate_timestamps"] = dup_removed

    # 8. Per-quarter robust asymmetric outlier removal (preserve negative transit dips!).
    keep_mask = np.ones(len(t), dtype=bool)
    pos_sigma_thresh = float(cfg["positive_outlier_sigma"])
    neg_glitch_sigma = float(cfg["isolated_negative_glitch_sigma"])
    neigh_sigma = float(cfg["isolated_neighbor_max_sigma"])
    neigh_max_dt = float(cfg["isolated_neighbor_max_dt_days"])

    unique_quarters = np.unique(q)
    for q_id in unique_quarters:
        idx = np.flatnonzero(q == q_id)
        if len(idx) < 20:
            continue
        fq = f[idx]
        tq = t[idx]
        med, sigma = compute_robust_sigma(fq)
        if not (np.isfinite(sigma) and sigma > 0):
            continue

        # Positive cosmic rays / flares (safe to clip upper tail only).
        pos_out = fq > (med + pos_sigma_thresh * sigma)
        counts["removed_positive_outliers"] += int(pos_out.sum())
        keep_mask[idx[pos_out]] = False

        # Isolated single-cadence downward glitches ONLY (never multi-cadence transits!).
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
                    counts["removed_isolated_negative_glitches"] += 1

    t, f, e, q = t[keep_mask], f[keep_mask], e[keep_mask], q[keep_mask]
    counts["clean_cadences"] = int(len(t))

    return {"time_bkjd": t, "flux": f, "flux_err": e, "quarter": q}, counts


def compute_predicted_transits(
    t_min: float,
    t_max: float,
    epoch_bkjd: float,
    period_days: float,
) -> list[tuple[int, float]]:
    """Compute integer epochs n and BKJD midpoints t_n = t0 + n*P inside [t_min, t_max]."""
    if not (np.isfinite(t_min) and np.isfinite(t_max) and np.isfinite(epoch_bkjd)):
        return []
    if not (np.isfinite(period_days) and period_days > 0):
        return []

    n_start = math.ceil((t_min - epoch_bkjd) / period_days)
    n_end = math.floor((t_max - epoch_bkjd) / period_days)
    if n_end < n_start:
        return []
    return [(n, epoch_bkjd + n * period_days) for n in range(n_start, n_end + 1)]


def compute_window_half_width(period_days: float, duration_hours: float, cfg: dict[str, Any]) -> float | None:
    """Compute local window half-width in days, preventing overlap with adjacent transits."""
    duration_days = duration_hours / 24.0
    if not (np.isfinite(duration_days) and duration_days > 0):
        return None
    if not (np.isfinite(period_days) and period_days > 0):
        return None

    desired = max(
        float(cfg["window_half_width_durations"]) * duration_days,
        float(cfg["min_window_half_width_days"]),
    )
    period_cap = float(cfg["max_window_half_width_period_frac"]) * period_days
    half_width = min(desired, period_cap)

    # Ensure adequate out-of-transit context remains on both sides of the transit.
    if half_width < float(cfg["min_required_half_width_durations"]) * duration_days:
        return None
    return float(half_width)


def build_cnn_window(
    t_win: np.ndarray,
    f_win: np.ndarray,
    t_center: float,
    duration_days: float,
    half_width: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, float]] | tuple[None, str]:
    """Validate, locally normalize, and resample one transit-centered window."""
    if len(t_win) < int(cfg["min_window_total_cadences"]):
        return None, "too_few_cadences"

    # Reject windows with missing edges (transit near start/end of a quarter gap).
    max_edge_gap = float(cfg["max_edge_gap_days"])
    if (t_win[0] - (t_center - half_width)) > max_edge_gap:
        return None, "left_edge_gap"
    if ((t_center + half_width) - t_win[-1]) > max_edge_gap:
        return None, "right_edge_gap"

    # Never interpolate across large observational gaps.
    max_gap = float(np.max(np.diff(t_win))) if len(t_win) > 1 else half_width * 2.0
    if max_gap > float(cfg["max_internal_gap_days"]):
        return None, "internal_gap"

    # Coverage checks relative to nominal Kepler long-cadence sampling.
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

    # Out-of-transit baseline calculation.
    oot_mask = np.abs(rel_t) > (float(cfg["oot_exclusion_durations"]) * duration_days)
    min_oot = int(cfg["min_oot_cadences"])
    if int(oot_mask.sum()) < min_oot:
        oot_mask = np.abs(rel_t) > (float(cfg["oot_fallback_exclusion_durations"]) * duration_days)
    if int(oot_mask.sum()) < min_oot:
        return None, "insufficient_oot_baseline"

    oot_median, oot_sigma = compute_robust_sigma(f_win[oot_mask])
    if not (np.isfinite(oot_median) and oot_median > 0):
        return None, "invalid_oot_median"

    rel_flux = (f_win / oot_median) - 1.0
    rel_sigma = (oot_sigma / oot_median) if (np.isfinite(oot_sigma) and oot_sigma > 0) else float(np.std(rel_flux[oot_mask]))
    if not np.isfinite(rel_sigma) or rel_sigma <= 0:
        rel_sigma = 1e-6

    # Measure empirical dip amplitude inside transit for shape normalization & metadata.
    in_transit_rel = rel_flux[in_transit_mask]
    dip_p05 = float(np.percentile(in_transit_rel, 5))
    dip_depth_measured = float(max(0.0, -np.median(in_transit_rel)))
    depth_ppm_measured = dip_depth_measured * 1e6

    # Interpolate strictly across verified gap-free observations onto fixed grid.
    num_bins = int(cfg["fixed_length_bins"])
    grid = np.linspace(-half_width, +half_width, num_bins, dtype=np.float64)
    grid_rel_flux = np.interp(grid, rel_t, rel_flux)

    # Channel 0: shape-normalized local flux (baseline 0, dip toward -1).
    shape_scale = max(abs(dip_p05), 3.0 * rel_sigma, 1e-6)
    ch0 = np.clip(grid_rel_flux / shape_scale, -float(cfg["shape_clip_abs"]), float(cfg["shape_clip_abs"]))

    # Channel 1: signed log relative flux (preserves depth order-of-magnitude).
    log_scale = float(cfg["log_depth_scale_factor"])
    log_div = float(cfg["log_depth_divisor"])
    ch1 = np.sign(grid_rel_flux) * np.log1p(np.abs(grid_rel_flux) * log_scale) / log_div

    window = np.stack([ch0, ch1], axis=0).astype(np.float32)
    if not np.all(np.isfinite(window)):
        return None, "nonfinite_output"

    metrics = {
        "observed_cadences": int(len(t_win)),
        "expected_cadences": round(float(expected_total), 1),
        "coverage_frac": round(float(coverage_frac), 4),
        "in_transit_cadences": in_transit_count,
        "in_transit_coverage_frac": round(float(in_transit_cov), 4),
        "oot_cadences": int(oot_mask.sum()),
        "max_internal_gap_days": round(float(max_gap), 5),
        "oot_median_flux": float(oot_median),
        "oot_rel_sigma": float(rel_sigma),
        "measured_dip_ppm": round(depth_ppm_measured, 2),
        "shape_norm_scale": float(shape_scale),
        "window_half_width_days": round(float(half_width), 5),
    }
    return window, metrics


def split_targets_stratified(
    target_labels_df: pd.DataFrame,
    seed: int,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> dict[int, str]:
    """Stratified split at unique kepid level -> {kepid: 'train'|'val'|'test'}.

    Sorts by kepid first so split assignments are completely invariant to input row order.
    """
    ordered = target_labels_df.sort_values("kepid", ascending=True).reset_index(drop=True)
    kepids = ordered["kepid"].to_numpy()
    labels = ordered["label"].to_numpy()

    temp_frac = val_frac + test_frac
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=temp_frac, random_state=seed)
    train_idx, temp_idx = next(sss1.split(kepids, labels))

    val_share_of_temp = test_frac / temp_frac
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_share_of_temp, random_state=seed + 1)
    val_rel_idx, test_rel_idx = next(sss2.split(kepids[temp_idx], labels[temp_idx]))

    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    mapping: dict[int, str] = {}
    for idx in train_idx:
        mapping[int(kepids[idx])] = "train"
    for idx in val_idx:
        mapping[int(kepids[idx])] = "val"
    for idx in test_idx:
        mapping[int(kepids[idx])] = "test"
    return mapping


def run_preprocessing(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG if cfg is None else cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)
    manifest = manifest.loc[manifest["downloaded"] == True].copy()  # noqa: E712

    all_windows: list[np.ndarray] = []
    all_labels: list[int] = []
    all_meta_rows: list[dict[str, Any]] = []

    target_reports: list[dict[str, Any]] = []
    rejected_targets: list[dict[str, Any]] = []
    cleaning_totals: dict[str, int] = {
        "raw_cadences": 0,
        "removed_nonfinite_time": 0,
        "removed_nonfinite_flux": 0,
        "removed_nonpositive_flux": 0,
        "removed_quality_flag": 0,
        "invalid_flux_err_flagged": 0,
        "removed_duplicate_timestamps": 0,
        "removed_positive_outliers": 0,
        "removed_isolated_negative_glitches": 0,
        "clean_cadences": 0,
    }
    window_rejection_reasons: dict[str, int] = {}

    for _, row in manifest.iterrows():
        kepid = int(row["kepid"])
        kepoi = str(row["kepoi_name"]).strip()
        disp = str(row["disposition"]).strip()
        if disp not in LABEL_MAP:
            rejected_targets.append(
                {"kepid": kepid, "kepoi_name": kepoi, "disposition": disp, "reason": "excluded_disposition"}
            )
            continue
        label = int(LABEL_MAP[disp])

        npz_path = PROJECT_ROOT / str(row["local_file"])
        meta_path = PROJECT_ROOT / str(row["meta_file"])
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if str(meta.get("time_format", "")).lower() != "bkjd":
            rejected_targets.append(
                {"kepid": kepid, "kepoi_name": kepoi, "disposition": disp, "reason": "non_bkjd_time_format"}
            )
            continue

        period = float(meta["koi_period"])
        epoch_bkjd = float(meta["koi_time0bk"])
        duration_hr = float(meta["koi_duration"])
        depth_ppm_cat = float(meta["koi_depth"])
        duration_days = duration_hr / 24.0

        with np.load(npz_path) as data:
            raw_t = data["time_bkjd"]
            raw_f = data["pdcsap_flux"]
            raw_e = data["pdcsap_flux_err"]
            raw_q = data["quality"]
            raw_quarter = data["quarter"]

        cleaned, clean_counts = clean_lightcurve(raw_t, raw_f, raw_e, raw_q, raw_quarter, config)
        for key in cleaning_totals:
            cleaning_totals[key] += clean_counts[key]

        t_clean = cleaned["time_bkjd"]
        f_clean = cleaned["flux"]

        if len(t_clean) < int(config["min_clean_cadences_per_target"]):
            rejected_targets.append(
                {
                    "kepid": kepid,
                    "kepoi_name": kepoi,
                    "disposition": disp,
                    "reason": f"insufficient_clean_cadences ({len(t_clean)})",
                }
            )
            continue

        half_width = compute_window_half_width(period, duration_hr, config)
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

        usable_candidates: list[tuple[np.ndarray, dict[str, Any]]] = []
        target_rej: dict[str, int] = {}

        for epoch_idx, t_center in predicted:
            lo = int(np.searchsorted(t_clean, t_center - half_width, side="left"))
            hi = int(np.searchsorted(t_clean, t_center + half_width, side="right"))
            t_win = t_clean[lo:hi]
            f_win = f_clean[lo:hi]

            window, info = build_cnn_window(t_win, f_win, t_center, duration_days, half_width, config)
            if window is None:
                reason = str(info)
                target_rej[reason] = target_rej.get(reason, 0) + 1
                window_rejection_reasons[reason] = window_rejection_reasons.get(reason, 0) + 1
                continue

            meta_row = {
                "kepid": kepid,
                "kepoi_name": kepoi,
                "koi_disposition": disp,
                "label": label,
                "epoch_index": int(epoch_idx),
                "transit_midpoint_bkjd": round(float(t_center), 6),
                "koi_period_days": period,
                "koi_time0bk": epoch_bkjd,
                "koi_duration_hours": duration_hr,
                "koi_depth_ppm_catalog": depth_ppm_cat,
                "kois_on_target_count": int(meta.get("kois_on_target_count", 1)),
                "all_dispositions_on_target": str(meta.get("all_dispositions_on_target", disp)),
                **info,
            }
            usable_candidates.append((window, meta_row))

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

        # Even chronological subsampling to prevent short-period stars dominating.
        max_w = int(config["max_windows_per_target"])
        if len(usable_candidates) > max_w:
            pick_indices = np.linspace(0, len(usable_candidates) - 1, max_w, dtype=int)
            selected = [usable_candidates[i] for i in pick_indices]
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
                "label": label,
                "raw_cadences": clean_counts["raw_cadences"],
                "clean_cadences": clean_counts["clean_cadences"],
                "predicted_transits": len(predicted),
                "usable_windows": len(usable_candidates),
                "selected_windows": len(selected),
            }
        )

    X_all = np.stack(all_windows, axis=0).astype(np.float32)
    y_all = np.asarray(all_labels, dtype=np.int64)
    meta_df = pd.DataFrame(all_meta_rows)

    # Target-grouped stratified split (by unique kepid!).
    target_df = (
        meta_df[["kepid", "kepoi_name", "koi_disposition", "label"]]
        .drop_duplicates(subset=["kepid"])
        .reset_index(drop=True)
    )
    split_map = split_targets_stratified(
        target_df,
        seed=int(config["random_seed"]),
        val_frac=float(config["split_ratios"]["val"]),
        test_frac=float(config["split_ratios"]["test"]),
    )
    meta_df["split"] = meta_df["kepid"].map(split_map)

    split_stats: dict[str, Any] = {}
    split_kepids: dict[str, set[int]] = {}
    for split_name in ("train", "val", "test"):
        mask = (meta_df["split"] == split_name).to_numpy()
        X_s = X_all[mask]
        y_s = y_all[mask]
        m_s = meta_df.loc[mask].reset_index(drop=True)

        np.save(output_dir / f"X_{split_name}.npy", X_s)
        np.save(output_dir / f"y_{split_name}.npy", y_s)
        m_s.to_csv(output_dir / f"{split_name}_metadata.csv", index=False)

        unique_ids = set(m_s["kepid"].astype(int).tolist())
        split_kepids[split_name] = unique_ids
        pos_win = int((y_s == 1).sum())
        neg_win = int((y_s == 0).sum())
        target_cls = m_s[["kepid", "label"]].drop_duplicates()["label"].value_counts().to_dict()
        split_stats[split_name] = {
            "unique_targets": len(unique_ids),
            "targets_confirmed": int(target_cls.get(1, 0)),
            "targets_false_positive": int(target_cls.get(0, 0)),
            "total_windows": int(len(y_s)),
            "windows_confirmed": pos_win,
            "windows_false_positive": neg_win,
            "positive_fraction": round(pos_win / max(len(y_s), 1), 4),
            "X_shape": list(X_s.shape),
            "y_shape": list(y_s.shape),
        }

    # Verify zero target leakage across all split pairs.
    overlap_tv = len(split_kepids["train"] & split_kepids["val"])
    overlap_tt = len(split_kepids["train"] & split_kepids["test"])
    overlap_vt = len(split_kepids["val"] & split_kepids["test"])

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(manifest_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "targets_in_manifest": int(len(manifest)),
        "targets_processed_usable": int(len(target_reports)),
        "targets_rejected": int(len(rejected_targets)),
        "rejected_targets": rejected_targets,
        "cleaning_totals": cleaning_totals,
        "total_extracted_windows": int(len(y_all)),
        "total_windows_confirmed": int((y_all == 1).sum()),
        "total_windows_false_positive": int((y_all == 0).sum()),
        "input_shape_per_window": list(X_all.shape[1:]),
        "dtype": str(X_all.dtype),
        "window_rejection_reasons": dict(sorted(window_rejection_reasons.items(), key=lambda x: -x[1])),
        "splits": split_stats,
        "leakage_check": {
            "train_val_kepid_overlap": overlap_tv,
            "train_test_kepid_overlap": overlap_tt,
            "val_test_kepid_overlap": overlap_vt,
            "passed": (overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0),
        },
        "label_scientific_note": (
            "CONFIRMED=1, FALSE POSITIVE=0 for the binary pilot experiment. "
            "CANDIDATE objects are excluded. FALSE POSITIVE indicates the NASA catalogue "
            "rejected the specific KOI signal, not that every measurement of the star is "
            "a negative signal. Model predictions are not scientific confirmation."
        ),
        "target_summary": target_reports,
    }

    (output_dir / "preprocessing_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (output_dir / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 4 Kepler preprocessing pipeline.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    report = run_preprocessing(args.manifest, args.output_dir)

    print("=" * 72)
    print("PHASE 4 SCIENTIFIC PREPROCESSING REPORT")
    print("=" * 72)
    print(f"Usable targets   : {report['targets_processed_usable']} / {report['targets_in_manifest']}")
    print(f"Rejected targets : {report['targets_rejected']}")
    for rej in report["rejected_targets"]:
        print(f"  - KIC {rej['kepid']} ({rej['kepoi_name']}, {rej['disposition']}): {rej['reason']}")
    print("-" * 72)
    ct = report["cleaning_totals"]
    print(f"Raw cadences     : {ct['raw_cadences']:,}")
    print(f"Clean cadences   : {ct['clean_cadences']:,} ({ct['clean_cadences']/ct['raw_cadences']*100:.2f}%)")
    print(
        f"Removed          : nonfin_f={ct['removed_nonfinite_flux']:,}, "
        f"qflag={ct['removed_quality_flag']:,}, "
        f"pos_out={ct['removed_positive_outliers']:,}, "
        f"iso_neg={ct['removed_isolated_negative_glitches']:,}, "
        f"dup_t={ct['removed_duplicate_timestamps']:,}"
    )
    print("-" * 72)
    print(
        f"Total windows    : {report['total_extracted_windows']:,} "
        f"(CONFIRMED={report['total_windows_confirmed']:,}, "
        f"FALSE POSITIVE={report['total_windows_false_positive']:,})"
    )
    print(f"Input shape/item : {tuple(report['input_shape_per_window'])} ({report['dtype']})")
    print("Splits (grouped strictly by kepid):")
    for sp, info in report["splits"].items():
        print(
            f"  {sp:<6}: targets={info['unique_targets']:>2} "
            f"(C={info['targets_confirmed']:>2}, FP={info['targets_false_positive']:>2}) | "
            f"windows={info['total_windows']:>4} "
            f"(C={info['windows_confirmed']:>4}, FP={info['windows_false_positive']:>4}, "
            f"pos={info['positive_fraction']*100:.1f}%) | X={tuple(info['X_shape'])}"
        )
    lc = report["leakage_check"]
    print(
        f"Leakage check    : {'PASS' if lc['passed'] else 'FAIL'} "
        f"(overlaps: tv={lc['train_val_kepid_overlap']}, "
        f"tt={lc['train_test_kepid_overlap']}, vt={lc['val_test_kepid_overlap']})"
    )
    print(f"Saved outputs to : {args.output_dir}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
