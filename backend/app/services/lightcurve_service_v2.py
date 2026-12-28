"""Read-only Transit Analysis Laboratory service with bounded LRU cache.

Reuses verified Track A / Track B lossless NPZ archives and frozen geometry/
cleaning/window helpers from ``ml.training.preprocess_lightcurves`` and
``ml.training.preprocess_lightcurves_v2`` without modifying any source artifact.

Key scientific safeguards:
- Preserves exact BKJD time system (BJD - 2454833.0).
- Explicitly separates 4 representations:
    1. raw observed flux
    2. cleaned observed flux
    3. normalized flux (local or global baseline)
    4. resampled (2, 101) CNN model-input window
- Never interpolates missing cadences and never presents gaps as measured data.
- Downsamples ONLY for visualization using min/max envelope bucketing that
  preserves exact endpoints and extreme dips/spikes.
- Bounds in-memory target datasets via an OrderedDict LRU cache (strictly
  clamped to [8, 16] targets).
"""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from backend.app.config import PROJECT_ROOT
from ml.training.preprocess_lightcurves import (
    DEFAULT_CONFIG,
    KEPLER_LC_CADENCE_DAYS,
    compute_predicted_transits,
    compute_robust_sigma,
    compute_window_half_width,
)
from ml.training.preprocess_lightcurves_v2 import (
    KNOWN_BITS,
    QUALITY_POLICIES,
    SIBLING_POLICIES,
    _load_sibling_map,
    analyze_sibling_contamination,
    build_cnn_window_v2,
    clean_lightcurve_v2,
)

CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
TRACKA_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackA" / "extraction_manifest_trackA_v2.csv"
)
TRACKB_LEDGER_B2_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackB" / "trackB_selection_ledger_b2.csv"
)
TRACKB_B3_SUMMARY_PATH = (
    PROJECT_ROOT / "data" / "processed_v2" / "trackB" / "trackB_stageB3_summary.json"
)

BKJD_OFFSET = 2454833.0
DEFAULT_LRU_CAPACITY = 12
MIN_LRU_CAPACITY = 8
MAX_LRU_CAPACITY = 16
MAX_RETURNED_POINTS = 4000
MIN_RETURNED_POINTS = 100
GAP_THRESHOLD_DAYS = 0.25  # ~12 missing LC cadences = explicit visual gap marker

TRACK_ALLOWED_POLICIES: dict[str, dict[str, tuple[str, str]]] = {
    "trackA": {
        "default_policyA": ("default", "policyA"),
        "default_policyB": ("default", "policyB"),
        "default_policyC": ("default", "policyC"),
        "default_policyD": ("default", "policyD"),
        "hard_policyB": ("hard", "policyB"),
    },
    "trackB": {
        "default_policyA": ("default", "policyA"),
        "default_policyB": ("default", "policyB"),
        "hard_policyB": ("hard", "policyB"),
    },
}


class TargetNotFoundError(LookupError):
    """Raised when a requested KIC/KOI target has no local raw v2 light curve."""


class InvalidLabParameterError(ValueError):
    """Raised when policy, track, time range, or point limit parameters are invalid."""


class LightCurveArtifactError(RuntimeError):
    """Raised when a required raw NPZ/metadata archive is missing or corrupted."""


def bkjd_to_bjd(time_bkjd: float) -> float:
    """Convert Kepler BKJD timestamp to Barycentric Julian Date (BJD)."""
    return float(time_bkjd) + BKJD_OFFSET


def bjd_to_bkjd(time_bjd: float) -> float:
    """Convert BJD timestamp to Kepler BKJD (BJD - 2454833.0)."""
    return float(time_bjd) - BKJD_OFFSET


def compute_folded_phase_days(
    time_bkjd: np.ndarray,
    epoch_bkjd: float,
    period_days: float,
) -> np.ndarray:
    """Wrap timestamps symmetrically around predicted midpoint in [-P/2, +P/2)."""
    half_p = 0.5 * period_days
    return ((time_bkjd - epoch_bkjd + half_p) % period_days) - half_p


def detect_time_gaps(
    time_sorted: np.ndarray,
    gap_threshold_days: float = GAP_THRESHOLD_DAYS,
    max_gaps: int = 120,
) -> list[dict[str, float]]:
    """Return chronological gaps exceeding gap_threshold_days (never filled)."""
    if len(time_sorted) < 2:
        return []
    dt = np.diff(time_sorted)
    idx = np.flatnonzero(dt > gap_threshold_days)
    gaps: list[dict[str, float]] = []
    for i in idx[:max_gaps]:
        gaps.append(
            {
                "start_bkjd": round(float(time_sorted[i]), 5),
                "end_bkjd": round(float(time_sorted[i + 1]), 5),
                "duration_days": round(float(dt[i]), 5),
            }
        )
    return gaps


def downsample_envelope(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int,
    extra: Optional[dict[str, np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], bool]:
    """Visualization-only min/max envelope downsampling preserving endpoints & dips.

    Always keeps index 0, index len-1, and the min & max y indices within each
    bucket so sharp transit dips and outlier spikes remain visible.
    """
    n = int(len(x))
    extra_in = extra or {}
    if n <= max_points or max_points < 4:
        return x, y, {k: v for k, v in extra_in.items()}, False

    keep_idx: list[int] = [0]
    inner_buckets = max(1, (max_points - 2) // 2)
    edges = np.linspace(1, n - 1, inner_buckets + 1, dtype=int)
    for b in range(inner_buckets):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            continue
        seg = y[lo:hi]
        finite_pos = np.flatnonzero(np.isfinite(seg))
        if len(finite_pos) == 0:
            keep_idx.append(lo)
            continue
        vals = seg[finite_pos]
        i_min = lo + int(finite_pos[int(np.argmin(vals))])
        i_max = lo + int(finite_pos[int(np.argmax(vals))])
        if i_min <= i_max:
            keep_idx.append(i_min)
            if i_max != i_min:
                keep_idx.append(i_max)
        else:
            keep_idx.append(i_max)
            keep_idx.append(i_min)
    keep_idx.append(n - 1)
    idx_arr = np.asarray(sorted(set(keep_idx)), dtype=np.int64)
    extra_out = {k: v[idx_arr] for k, v in extra_in.items()}
    return x[idx_arr], y[idx_arr], extra_out, True


def _safe_num(val: Any, digits: int = 6) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


class _BoundedTargetCache:
    """Thread-safe OrderedDict LRU cache capped strictly between 8 and 16 items."""

    def __init__(self, max_size: int = DEFAULT_LRU_CAPACITY) -> None:
        self.max_size = max(MIN_LRU_CAPACITY, min(MAX_LRU_CAPACITY, int(max_size)))
        self._store: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: tuple[str, int]) -> Optional[dict[str, Any]]:
        with self._lock:
            val = self._store.get(key)
            if val is None:
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    def put(self, key: tuple[str, int], value: dict[str, Any]) -> None:
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
                self._store[key] = value
                return
            if len(self._store) >= self.max_size:
                self._store.popitem(last=False)
                self.evictions += 1
            self._store[key] = value

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "capacity": self.max_size,
                "current_size": len(self._store),
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
            }


class LightCurveServiceV2:
    """Read-only light-curve access & signal preparation for Transit Lab and Diagnostics."""

    def __init__(
        self,
        max_cache_items: int = DEFAULT_LRU_CAPACITY,
        catalog_path: Path = CATALOG_PATH,
        tracka_manifest_path: Path = TRACKA_MANIFEST_PATH,
        trackb_ledger_b2_path: Path = TRACKB_LEDGER_B2_PATH,
        trackb_b3_summary_path: Path = TRACKB_B3_SUMMARY_PATH,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.catalog_path = catalog_path
        self.tracka_manifest_path = tracka_manifest_path
        self.trackb_ledger_b2_path = trackb_ledger_b2_path
        self.trackb_b3_summary_path = trackb_b3_summary_path
        self.project_root = project_root
        self._cache = _BoundedTargetCache(max_cache_items)
        self._targets_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        self._targets_list: list[dict[str, Any]] = []
        self._sib_map: Optional[dict[int, list[dict[str, Any]]]] = None
        self._index_loaded = False
        self._init_lock = threading.Lock()

    def _ensure_index(self) -> None:
        if self._index_loaded:
            return
        with self._init_lock:
            if self._index_loaded:
                return
            entries: list[dict[str, Any]] = []
            by_key: dict[tuple[str, str], dict[str, Any]] = {}

            if self.tracka_manifest_path.exists():
                ta = pd.read_csv(self.tracka_manifest_path)
                for row in ta.itertuples(index=False):
                    rec = {
                        "track": "trackA",
                        "kepid": int(row.kepid),
                        "kepoi_name": str(row.kepoi_name).strip(),
                        "koi_disposition": str(row.koi_disposition).strip().upper(),
                        "split": str(row.v1_split).strip() if pd.notna(row.v1_split) else "excluded",
                        "usable": bool(row.usable_in_v1_split),
                        "npz_rel": str(row.npz_file),
                        "meta_rel": str(row.meta_file),
                        "available_policies": list(TRACK_ALLOWED_POLICIES["trackA"].keys()),
                    }
                    entries.append(rec)
                    by_key[("trackA", rec["kepoi_name"].upper())] = rec
                    by_key[("trackA", str(rec["kepid"]))] = rec

            rejected_b3: set[int] = set()
            if self.trackb_b3_summary_path.exists():
                b3s = json.loads(self.trackb_b3_summary_path.read_text(encoding="utf-8"))
                for rt in b3s.get("runs", {}).get("default_policyA", {}).get("rejected_targets", []):
                    rejected_b3.add(int(rt["kepid"]))

            if self.trackb_ledger_b2_path.exists():
                tb = pd.read_csv(self.trackb_ledger_b2_path)
                inc = tb.loc[tb["final_inclusion_status"] == "included"]
                for row in inc.itertuples(index=False):
                    kepid = int(row.kepid)
                    rec = {
                        "track": "trackB",
                        "kepid": kepid,
                        "kepoi_name": str(row.representative_kepoi).strip(),
                        "koi_disposition": str(row.koi_disposition).strip().upper(),
                        "split": str(row.inherited_split).strip() if pd.notna(row.inherited_split) else None,
                        "usable": kepid not in rejected_b3,
                        "npz_rel": str(row.npz_file),
                        "meta_rel": str(row.meta_file),
                        "available_policies": list(TRACK_ALLOWED_POLICIES["trackB"].keys()),
                    }
                    entries.append(rec)
                    by_key[("trackB", rec["kepoi_name"].upper())] = rec
                    by_key[("trackB", str(rec["kepid"]))] = rec

            if self.catalog_path.exists():
                self._sib_map = _load_sibling_map(self.catalog_path)
            else:
                self._sib_map = {}

            entries.sort(key=lambda x: (x["track"], x["kepid"]))
            self._targets_list = entries
            self._targets_by_key = by_key
            self._index_loaded = True

    def list_targets(
        self,
        q: Optional[str] = None,
        track: Optional[str] = None,
        disposition: Optional[str] = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        self._ensure_index()
        if track is not None and track not in ("trackA", "trackB"):
            raise InvalidLabParameterError("Invalid track filter. Allowed: 'trackA', 'trackB'.")
        items = self._targets_list
        if track:
            items = [x for x in items if x["track"] == track]
        if disposition:
            du = disposition.strip().upper()
            items = [x for x in items if x["koi_disposition"] == du]
        if q and q.strip():
            nu = q.strip().upper()
            items = [x for x in items if nu in x["kepoi_name"].upper() or nu in str(x["kepid"])]
        capped = min(max(1, limit), 400)
        return {
            "total_available_targets": len(self._targets_list),
            "total_matching": len(items),
            "cache_stats": self._cache.stats(),
            "items": [
                {
                    "track": x["track"],
                    "kepid": x["kepid"],
                    "kepoi_name": x["kepoi_name"],
                    "koi_disposition": x["koi_disposition"],
                    "split": x["split"],
                    "usable": x["usable"],
                    "available_policies": x["available_policies"],
                }
                for x in items[:capped]
            ],
        }

    def resolve_target(self, identifier: str, track: Optional[str] = None) -> dict[str, Any]:
        self._ensure_index()
        key = identifier.strip().upper()
        if not key:
            raise InvalidLabParameterError("Target identifier cannot be empty.")
        if track is not None:
            if track not in ("trackA", "trackB"):
                raise InvalidLabParameterError("Invalid track. Allowed: 'trackA', 'trackB'.")
            hit = self._targets_by_key.get((track, key))
            if hit is None:
                raise TargetNotFoundError(f"Target '{identifier}' not found in {track}.")
            return hit
        # Prefer Track B (larger DR25 cohort) if unspecified, then Track A.
        hit = self._targets_by_key.get(("trackB", key)) or self._targets_by_key.get(("trackA", key))
        if hit is None:
            raise TargetNotFoundError(f"Target '{identifier}' has no local raw v2 light curve.")
        return hit

    def load_raw_bundle(self, target_info: dict[str, Any]) -> dict[str, Any]:
        cache_key = (target_info["track"], int(target_info["kepid"]))
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        npz_path = self.project_root / target_info["npz_rel"]
        meta_path = self.project_root / target_info["meta_rel"]
        if not npz_path.exists() or not meta_path.exists():
            raise LightCurveArtifactError(
                f"Local raw archive or metadata missing for KIC {target_info['kepid']} ({target_info['track']})."
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with np.load(npz_path) as data:
                arrays = {
                    "time_bkjd": data["time_bkjd"].astype(np.float64, copy=True),
                    "pdcsap_flux": data["pdcsap_flux"].astype(np.float64, copy=True),
                    "pdcsap_flux_err": data["pdcsap_flux_err"].astype(np.float64, copy=True),
                    "sap_quality": data["sap_quality"].astype(np.int32, copy=True),
                    "quarter": data["quarter"].astype(np.int16, copy=True),
                    "cadenceno": data["cadenceno"].astype(np.int64, copy=True),
                }
        except Exception as exc:
            raise LightCurveArtifactError(
                f"Failed to read raw NPZ archive for KIC {target_info['kepid']}."
            ) from exc

        bundle = {"info": target_info, "meta": meta, "arrays": arrays}
        self._cache.put(cache_key, bundle)
        return bundle

    def get_siblings_for_target(self, kepid: int) -> list[dict[str, Any]]:
        self._ensure_index()
        return (self._sib_map or {}).get(int(kepid), [])

    def get_cache_stats(self) -> dict[str, int]:
        return self._cache.stats()

    def build_lightcurve_response(
        self,
        identifier: str,
        track: Optional[str] = None,
        policy: str = "default_policyB",
        quarter: Optional[int] = None,
        epoch_index: Optional[int] = None,
        time_min_bkjd: Optional[float] = None,
        time_max_bkjd: Optional[float] = None,
        max_points: int = 1200,
    ) -> dict[str, Any]:
        if max_points < MIN_RETURNED_POINTS or max_points > MAX_RETURNED_POINTS:
            raise InvalidLabParameterError(
                f"max_points must be between {MIN_RETURNED_POINTS} and {MAX_RETURNED_POINTS}."
            )
        if time_min_bkjd is not None and time_max_bkjd is not None and time_min_bkjd > time_max_bkjd:
            raise InvalidLabParameterError("time_min_bkjd cannot exceed time_max_bkjd.")

        target_info = self.resolve_target(identifier, track=track)
        allowed = TRACK_ALLOWED_POLICIES[target_info["track"]]
        if policy not in allowed:
            raise InvalidLabParameterError(
                f"Policy '{policy}' not supported for {target_info['track']}. Allowed: {sorted(allowed)}."
            )
        qpol, spol = allowed[policy]
        qp = QUALITY_POLICIES[qpol]
        bitmask_val = int(qp["bitmask_value"])

        bundle = self.load_raw_bundle(target_info)
        meta = bundle["meta"]
        arr = bundle["arrays"]

        cfg = dict(DEFAULT_CONFIG)
        cfg["quality_bitmask_name"] = qp["name"]
        cfg["quality_bitmask_value"] = bitmask_val
        cfg["sibling_policy"] = spol
        cfg["sibling_policy_description"] = SIBLING_POLICIES[spol]

        cleaned, cons, diag = clean_lightcurve_v2(
            arr["time_bkjd"],
            arr["pdcsap_flux"],
            arr["pdcsap_flux_err"],
            arr["sap_quality"],
            arr["quarter"],
            cfg,
            bitmask_val,
        )

        # Available quarters from raw finite-time observations.
        raw_t = arr["time_bkjd"]
        raw_f = arr["pdcsap_flux"]
        raw_q = arr["quarter"]
        valid_raw_t = np.isfinite(raw_t)
        avail_quarters = sorted(int(x) for x in np.unique(raw_q[valid_raw_t]))

        # Select optional quarter/time slice for visualization series.
        raw_mask = valid_raw_t & np.isfinite(raw_f)
        if quarter is not None:
            raw_mask &= raw_q == int(quarter)
        if time_min_bkjd is not None:
            raw_mask &= raw_t >= float(time_min_bkjd)
        if time_max_bkjd is not None:
            raw_mask &= raw_t <= float(time_max_bkjd)

        r_ord = np.argsort(raw_t[raw_mask], kind="mergesort")
        rt_sel = raw_t[raw_mask][r_ord]
        rf_sel = raw_f[raw_mask][r_ord]

        ct = cleaned["time_bkjd"]
        cf = cleaned["flux"]
        cq = cleaned["quarter"]
        c_mask = np.ones(len(ct), dtype=bool)
        if quarter is not None:
            c_mask &= cq == int(quarter)
        if time_min_bkjd is not None:
            c_mask &= ct >= float(time_min_bkjd)
        if time_max_bkjd is not None:
            c_mask &= ct <= float(time_max_bkjd)
        ct_sel = ct[c_mask]
        cf_sel = cf[c_mask]

        # Global normalized flux for overview view (clearly distinguished from local window normalization).
        global_med, _ = compute_robust_sigma(cf_sel) if len(cf_sel) else (float("nan"), float("nan"))
        cnorm_sel = (
            ((cf_sel / global_med) - 1.0)
            if (np.isfinite(global_med) and global_med > 0)
            else np.full_like(cf_sel, np.nan)
        )

        # Visualization downsampling (envelope preserves endpoints + dips/spikes).
        drt, drf, _, raw_ds = downsample_envelope(rt_sel, rf_sel, max_points)
        dct, dcf, dextra, clean_ds = downsample_envelope(
            ct_sel, cf_sel, max_points, extra={"norm": cnorm_sel}
        )
        dcn = dextra.get("norm", np.zeros(0))

        # Ephemeris & BKJD metadata.
        period = _safe_num(meta.get("koi_period"), 8)
        epoch_bkjd = _safe_num(meta.get("koi_time0bk"), 6)
        duration_hr = _safe_num(meta.get("koi_duration"), 4)
        depth_ppm = _safe_num(meta.get("koi_depth"), 2)
        ephem_ok = (
            period is not None and period > 0
            and epoch_bkjd is not None
            and duration_hr is not None and duration_hr > 0
        )

        phase_folded: dict[str, Any] = {"available": False, "points": [], "reason": "Ephemeris unavailable."}
        transit_centered: dict[str, Any] = {
            "available": False,
            "reason": "Ephemeris or clean observations unavailable.",
            "epochs": [],
            "selected_epoch_index": None,
            "model_input_window": None,
            "local_observed_points": [],
        }

        if ephem_ok and len(ct) > 0:
            assert period is not None and epoch_bkjd is not None and duration_hr is not None
            dur_days = duration_hr / 24.0
            hw = compute_window_half_width(period, duration_hr, cfg)

            # Phase-folded cleaned observations (using selected quarter/time slice).
            ph_base_t = ct_sel if len(ct_sel) else ct
            ph_base_f = cnorm_sel if len(ct_sel) else ((cf / np.median(cf)) - 1.0)
            ph = compute_folded_phase_days(ph_base_t, epoch_bkjd, period)
            ph_ord = np.argsort(ph, kind="mergesort")
            ph_s, pf_s = ph[ph_ord], ph_base_f[ph_ord]
            dph, dpf, _, ph_ds = downsample_envelope(ph_s, pf_s, min(max_points, 1200))
            phase_folded = {
                "available": True,
                "period_days": period,
                "epoch_bkjd": epoch_bkjd,
                "duration_days": round(dur_days, 5),
                "downsampled": ph_ds,
                "source_observation_count": int(len(ph_s)),
                "points": [
                    {"phase_days": round(float(a), 5), "phase_frac": round(float(a / period), 5), "norm_flux": _safe_num(b, 6)}
                    for a, b in zip(dph, dpf)
                ],
            }

            if hw is not None:
                pred = compute_predicted_transits(float(ct[0]), float(ct[-1]), epoch_bkjd, period)
                siblings = self.get_siblings_for_target(int(target_info["kepid"]))
                epoch_list: list[dict[str, Any]] = []
                usable_epochs: list[tuple[int, float, np.ndarray, dict[str, Any], np.ndarray, np.ndarray]] = []
                for e_idx, t_c in pred:
                    lo = int(np.searchsorted(ct, t_c - hw, side="left"))
                    hi = int(np.searchsorted(ct, t_c + hw, side="right"))
                    tw = ct[lo:hi]
                    fw = cf[lo:hi]
                    qw = cleaned["sap_quality"][lo:hi]
                    sm, smask = analyze_sibling_contamination(
                        tw, t_c, dur_days, hw, target_info["kepoi_name"], target_info["koi_disposition"], siblings
                    )
                    win, winfo = build_cnn_window_v2(tw, fw, qw, t_c, dur_days, hw, cfg, smask, sm, spol)
                    is_usable = win is not None
                    epoch_list.append(
                        {
                            "epoch_index": int(e_idx),
                            "midpoint_bkjd": round(float(t_c), 5),
                            "midpoint_bjd": round(bkjd_to_bjd(t_c), 5),
                            "observed_cadences": int(len(tw)),
                            "usable": is_usable,
                            "rejection_reason": None if is_usable else str(winfo),
                            "sibling_core_overlap": bool(sm["sibling_core_overlap"]),
                            "sibling_oot_overlap": bool(sm["sibling_oot_overlap"]),
                        }
                    )
                    if is_usable:
                        usable_epochs.append((int(e_idx), float(t_c), win, winfo, tw, fw))

                # Choose requested epoch or first usable epoch.
                chosen = None
                if epoch_index is not None:
                    for item in usable_epochs:
                        if item[0] == epoch_index:
                            chosen = item
                            break
                if chosen is None and usable_epochs:
                    chosen = usable_epochs[0]

                if chosen is not None:
                    ce_idx, ct_mid, cwin, cwinfo, ctw, cfw = chosen
                    oot_med = float(cwinfo["oot_median_flux"])
                    transit_centered = {
                        "available": True,
                        "window_half_width_days": round(float(hw), 5),
                        "transit_core_half_days": round(0.5 * dur_days, 5),
                        "oot_exclusion_half_days": round(float(cfg["oot_exclusion_durations"]) * dur_days, 5),
                        "selected_epoch_index": ce_idx,
                        "selected_midpoint_bkjd": round(ct_mid, 5),
                        "selected_midpoint_bjd": round(bkjd_to_bjd(ct_mid), 5),
                        "measured_dip_ppm": cwinfo.get("measured_dip_ppm"),
                        "oot_median_flux": round(oot_med, 3),
                        "oot_fallback_055_used": bool(cwinfo.get("oot_fallback_055_used")),
                        "sibling_oot_cadences_excluded": int(cwinfo.get("sibling_oot_cadences_excluded_from_baseline", 0)),
                        "epochs_total_predicted": len(epoch_list),
                        "epochs_usable": len(usable_epochs),
                        "epochs": epoch_list[:80],
                        "local_observed_points": [
                            {
                                "rel_days": round(float(t - ct_mid), 5),
                                "time_bkjd": round(float(t), 5),
                                "cleaned_flux": round(float(f), 3),
                                "local_norm_flux": round(float((f / oot_med) - 1.0), 6),
                            }
                            for t, f in zip(ctw, cfw)
                        ],
                        "model_input_window": {
                            "shape": [2, 101],
                            "note": "Resampled CNN input representation — NOT raw observed flux.",
                            "ch0_shape_normalized": [round(float(x), 6) for x in cwin[0]],
                            "ch1_signed_log_relative": [round(float(x), 6) for x in cwin[1]],
                        },
                    }
                else:
                    transit_centered = {
                        "available": False,
                        "reason": "No predicted transit epoch passed window coverage/gap/sibling acceptance checks under this policy.",
                        "epochs_total_predicted": len(epoch_list),
                        "epochs_usable": 0,
                        "epochs": epoch_list[:80],
                        "selected_epoch_index": None,
                        "model_input_window": None,
                        "local_observed_points": [],
                    }

        return {
            "target": {
                "track": target_info["track"],
                "kepid": target_info["kepid"],
                "kepoi_name": target_info["kepoi_name"],
                "koi_disposition": target_info["koi_disposition"],
                "split": target_info["split"],
                "usable_in_track": target_info["usable"],
                "policy": policy,
                "quality_bitmask_name": qp["name"],
                "quality_bitmask_value": bitmask_val,
                "sibling_policy_description": SIBLING_POLICIES[spol],
            },
            "time_convention": {
                "system": "BKJD",
                "definition": "BJD - 2454833.0",
                "bjd_offset": BKJD_OFFSET,
                "cadence_days_nominal": round(KEPLER_LC_CADENCE_DAYS, 7),
            },
            "ephemeris": {
                "available": ephem_ok,
                "koi_period_days": period,
                "koi_time0bk_bkjd": epoch_bkjd,
                "koi_time0_bjd": round(bkjd_to_bjd(epoch_bkjd), 5) if epoch_bkjd is not None else None,
                "koi_duration_hours": duration_hr,
                "koi_depth_ppm_catalog": depth_ppm,
            },
            "quarters_available": avail_quarters,
            "selected_quarter": quarter,
            "conservation": cons,
            "invalid_flux_err_sanitized": int(diag["invalid_flux_err_sanitized"]),
            "missing_cadence_summary": {
                "raw_total_rows": int(len(raw_t)),
                "nonfinite_time_rows": int((~np.isfinite(raw_t)).sum()),
                "nonfinite_pdcsap_flux_rows": int((~np.isfinite(raw_f)).sum()),
                "gaps_in_selected_cleaned": detect_time_gaps(ct_sel),
            },
            "representations": {
                "raw_observed_flux": {
                    "description": "Unmodified finite PDCSAP_FLUX observations (gaps omitted, never interpolated).",
                    "source_points": int(len(rt_sel)),
                    "returned_points": int(len(drt)),
                    "downsampled_envelope": raw_ds,
                    "points": [
                        {"time_bkjd": round(float(t), 5), "flux": round(float(f), 3)}
                        for t, f in zip(drt, drf)
                    ],
                },
                "cleaned_and_global_normalized_flux": {
                    "description": "Cleaned PDCSAP_FLUX after active quality/outlier policy alongside global median-normalized relative flux.",
                    "source_points": int(len(ct_sel)),
                    "returned_points": int(len(dct)),
                    "downsampled_envelope": clean_ds,
                    "global_median_flux": _safe_num(global_med, 3),
                    "points": [
                        {
                            "time_bkjd": round(float(t), 5),
                            "cleaned_flux": round(float(f), 3),
                            "global_norm_flux": _safe_num(nf, 6),
                        }
                        for t, f, nf in zip(dct, dcf, dcn)
                    ],
                },
                "phase_folded_normalized": phase_folded,
                "transit_centered": transit_centered,
            },
            "cache_stats": self._cache.stats(),
            "scientific_disclaimer": (
                "Predicted transit markers are derived from cumulative KOI ephemerides (unverified_cumulative_vs_dr25) "
                "and do NOT guarantee an observed transit. Gaps are preserved without interpolation. "
                "Model-input tensors are resampled representations distinct from physical flux."
            ),
        }
