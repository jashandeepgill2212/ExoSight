"""Read-only heuristic False-Positive Diagnostic Engine (ExoSight V2 Phase 2).

Computes investigative astrophysical indicators directly from original
(non-downsampled) observations, actual SAP_QUALITY bitmasks, and the frozen
KOI sibling map.

All outputs are strictly framed as:
  "Heuristic astrophysical screening indicators — not confirmed false-positive
   classifications."
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from lightkurve.utils import KeplerQualityFlags

from backend.app.services.lightcurve_service_v2 import (
    DEFAULT_CONFIG,
    InvalidLabParameterError,
    LightCurveServiceV2,
    TRACK_ALLOWED_POLICIES,
    compute_folded_phase_days,
)
from ml.training.preprocess_lightcurves import (
    compute_predicted_transits,
    compute_robust_sigma,
    compute_window_half_width,
)
from ml.training.preprocess_lightcurves_v2 import (
    KNOWN_BITS,
    QUALITY_POLICIES,
    analyze_sibling_contamination,
    clean_lightcurve_v2,
)

STATUS_AVAILABLE = "Available"
STATUS_INSUFFICIENT = "Insufficient Data"
STATUS_NOT_COMPUTABLE = "Not Computable"

UNAVAILABLE_EXTERNAL_DIAGNOSTICS = [
    {
        "name": "Pixel-level centroid shift / difference-image analysis",
        "status": STATUS_NOT_COMPUTABLE,
        "reason": "Target Pixel File (TPF) 2D pixel cubes are not stored locally; only 1D light-curve products exist.",
    },
    {
        "name": "Radial velocity / spectroscopic mass limits",
        "status": STATUS_NOT_COMPUTABLE,
        "reason": "No spectroscopic or radial-velocity observations exist in the local frozen KOI dataset.",
    },
    {
        "name": "High-resolution imaging / Gaia astrometry (RUWE)",
        "status": STATUS_NOT_COMPUTABLE,
        "reason": "AO/speckle imaging and Gaia companion metrics are absent from the 7-column cumulative KOI CSV.",
    },
    {
        "name": "Stellar parameters (Teff, log g, R_star, M_star)",
        "status": STATUS_NOT_COMPUTABLE,
        "reason": "Not present in data/raw/koi_catalog.csv; transit impact parameter / stellar density modeling cannot be run.",
    },
]


def _round_or_none(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def compute_odd_even_diagnostic(
    time_clean: np.ndarray,
    rel_flux: np.ndarray,
    epoch_bkjd: float,
    period_days: float,
    duration_days: float,
    min_cadences_per_parity: int = 5,
    min_epochs_per_parity: int = 2,
) -> dict[str, Any]:
    phase = compute_folded_phase_days(time_clean, epoch_bkjd, period_days)
    in_tr = np.abs(phase) <= (0.5 * duration_days)
    t_in = time_clean[in_tr]
    f_in = rel_flux[in_tr]
    epoch_num = np.rint((t_in - epoch_bkjd) / period_days).astype(np.int64)
    even_m = (epoch_num % 2) == 0
    odd_m = ~even_m

    n_even = int(even_m.sum())
    n_odd = int(odd_m.sum())
    ep_even = int(len(np.unique(epoch_num[even_m]))) if n_even else 0
    ep_odd = int(len(np.unique(epoch_num[odd_m]))) if n_odd else 0

    if n_even < min_cadences_per_parity or n_odd < min_cadences_per_parity or ep_even < min_epochs_per_parity or ep_odd < min_epochs_per_parity:
        return {
            "id": "odd_even_depth",
            "title": "Odd / Even Transit Depth Comparison",
            "status": STATUS_INSUFFICIENT,
            "value": None,
            "unit": "ppm",
            "summary": f"Insufficient parity coverage (even: {n_even} cad/{ep_even} ep; odd: {n_odd} cad/{ep_odd} ep).",
            "method_formula": "epoch_n = round((t - t0)/P); depth_even/odd = max(0, -median(rel_flux_in_transit)) × 1e6; diff = |even - odd|.",
            "observations_used": {"even_cadences": n_even, "odd_cadences": n_odd, "even_epochs": ep_even, "odd_epochs": ep_odd},
            "data_availability": f"Requires ≥{min_cadences_per_parity} cadences and ≥{min_epochs_per_parity} distinct epochs per parity.",
            "limitations": "Unequal sampling, transit-timing variations, or stellar spots can mimic odd/even differences.",
        }

    med_even, sig_even = compute_robust_sigma(f_in[even_m])
    med_odd, sig_odd = compute_robust_sigma(f_in[odd_m])
    d_even = float(-med_even * 1e6)
    d_odd = float(-med_odd * 1e6)
    diff_ppm = abs(d_even - d_odd)
    se_comb = math.sqrt((sig_even * 1e6) ** 2 / max(n_even, 1) + (sig_odd * 1e6) ** 2 / max(n_odd, 1))
    z_score = (diff_ppm / se_comb) if se_comb > 0 else None

    return {
        "id": "odd_even_depth",
        "title": "Odd / Even Transit Depth Comparison",
        "status": STATUS_AVAILABLE,
        "value": {
            "even_depth_ppm": _round_or_none(d_even, 1),
            "odd_depth_ppm": _round_or_none(d_odd, 1),
            "abs_diff_ppm": _round_or_none(diff_ppm, 1),
            "approx_z_ratio": _round_or_none(z_score, 2),
        },
        "unit": "ppm",
        "summary": f"Even={d_even:.1f} ppm ({ep_even} ep) vs. Odd={d_odd:.1f} ppm ({ep_odd} ep); |Δ|={diff_ppm:.1f} ppm.",
        "method_formula": "epoch_n = round((t - t0)/P); depth = -median(rel_flux[|phase|<=0.5·Tdur]) × 1e6; z ≈ |Δ| / sqrt(σ_even²/N_even + σ_odd²/N_odd).",
        "observations_used": {"even_cadences": n_even, "odd_cadences": n_odd, "even_epochs": ep_even, "odd_epochs": ep_odd},
        "data_availability": "Unequal even/odd cadence counts preserved explicitly (no balancing/imputation).",
        "limitations": "Approximate MAD standard error ignores correlated red noise; large z does NOT prove an eclipsing binary.",
    }


def compute_secondary_eclipse_diagnostic(
    time_clean: np.ndarray,
    rel_flux: np.ndarray,
    epoch_bkjd: float,
    period_days: float,
    duration_days: float,
    min_secondary_cadences: int = 10,
) -> dict[str, Any]:
    if period_days <= 2.0 * duration_days:
        return {
            "id": "secondary_eclipse",
            "title": "Secondary Eclipse / Phase-0.5 Dip Search",
            "status": STATUS_NOT_COMPUTABLE,
            "value": None,
            "unit": "ppm",
            "summary": "Period is too short relative to transit duration for an isolated phase-0.5 search.",
            "method_formula": "Requires P > 2·Tdur; search |phase_frac - 0.5| ≤ 0.05 vs. baseline phase_frac ∈ [0.20,0.35] ∪ [0.65,0.80].",
            "observations_used": {"secondary_cadences": 0, "baseline_cadences": 0},
            "data_availability": "Geometry unsuitable for phase-0.5 separation.",
            "limitations": "Eccentric binaries may show secondary eclipses away from phase 0.5.",
        }

    # Scale phase-0.5 window to transit duration (clamped to [0.01, 0.05] phase fraction)
    # so narrow eclipses are not washed out by the median of a wider flat baseline.
    half_sec_frac = min(0.05, max(0.01, 0.5 * duration_days / period_days))
    ph_frac = ((time_clean - epoch_bkjd) / period_days) % 1.0
    sec_m = np.abs(ph_frac - 0.5) <= half_sec_frac
    base_m = ((ph_frac >= 0.20) & (ph_frac <= 0.35)) | ((ph_frac >= 0.65) & (ph_frac <= 0.80))
    n_sec, n_base = int(sec_m.sum()), int(base_m.sum())
    if n_sec < min_secondary_cadences or n_base < 20:
        return {
            "id": "secondary_eclipse",
            "title": "Secondary Eclipse / Phase-0.5 Dip Search",
            "status": STATUS_INSUFFICIENT,
            "value": None,
            "unit": "ppm",
            "summary": f"Insufficient observations near phase 0.5 ({n_sec} cad) or baseline ({n_base} cad).",
            "method_formula": f"Search |phase_frac - 0.5| ≤ {half_sec_frac:.4f} (scaled to 0.5·Tdur/P) vs. baseline [0.20,0.35] ∪ [0.65,0.80].",
            "observations_used": {"secondary_cadences": n_sec, "baseline_cadences": n_base},
            "data_availability": f"Requires ≥{min_secondary_cadences} phase-0.5 cadences and ≥20 baseline cadences.",
            "limitations": "Only searches circular phase-0.5; misses eccentric secondary eclipses.",
        }

    sec_med, _ = compute_robust_sigma(rel_flux[sec_m])
    base_med, base_sig = compute_robust_sigma(rel_flux[base_m])
    dip_ppm = (base_med - sec_med) * 1e6
    se = (base_sig * 1e6) / math.sqrt(max(n_sec, 1))
    snr = (dip_ppm / se) if se > 0 else None

    return {
        "id": "secondary_eclipse",
        "title": "Secondary Eclipse / Phase-0.5 Dip Search",
        "status": STATUS_AVAILABLE,
        "value": {
            "phase_05_dip_ppm": _round_or_none(dip_ppm, 1),
            "search_half_width_phase": _round_or_none(half_sec_frac, 4),
            "baseline_sigma_ppm": _round_or_none(base_sig * 1e6, 1),
            "approx_snr": _round_or_none(snr, 2),
        },
        "unit": "ppm",
        "summary": f"Phase-0.5 median dip = {dip_ppm:.1f} ppm (approx. SNR={snr:.2f})" if snr is not None else f"Phase-0.5 median dip = {dip_ppm:.1f} ppm.",
        "method_formula": f"dip = (median_baseline - median_phase0.5[±{half_sec_frac:.4f}]) × 1e6; SNR ≈ dip / (σ_MAD_baseline / sqrt(N_sec)).",
        "observations_used": {"secondary_cadences": n_sec, "baseline_cadences": n_base},
        "data_availability": "Uses cleaned folded observations across full baseline.",
        "limitations": "Assumes circular orbit (e=0). Hot Jupiters can exhibit weak secondary occultations; correlated noise can inflate SNR.",
    }


def compute_vu_morphology_diagnostic(
    time_clean: np.ndarray,
    rel_flux: np.ndarray,
    epoch_bkjd: float,
    period_days: float,
    duration_days: float,
) -> dict[str, Any]:
    phase = compute_folded_phase_days(time_clean, epoch_bkjd, period_days)
    core_m = np.abs(phase) <= (0.25 * duration_days)
    wing_m = (np.abs(phase) > (0.25 * duration_days)) & (np.abs(phase) <= (0.50 * duration_days))
    n_core, n_wing = int(core_m.sum()), int(wing_m.sum())
    if n_core < 5 or n_wing < 5:
        return {
            "id": "vu_morphology",
            "title": "Transit Shape (V-like vs. U-like Morphology)",
            "status": STATUS_INSUFFICIENT,
            "value": None,
            "unit": "ratio",
            "summary": f"Insufficient folded in-transit coverage (inner={n_core}, wing={n_wing}).",
            "method_formula": "wing_to_core_ratio = median_depth(0.25..0.50 Tdur) / median_depth(0..0.25 Tdur). Higher ≈ flatter/U-shaped; lower ≈ V-shaped.",
            "observations_used": {"inner_core_cadences": n_core, "wing_cadences": n_wing},
            "data_availability": "Requires ≥5 cadences in both inner core and transit wing.",
            "limitations": "A V-shaped transit does NOT prove an eclipsing binary (grazing exoplanets also appear V-shaped).",
        }

    d_core = float(-np.median(rel_flux[core_m]))
    d_wing = float(-np.median(rel_flux[wing_m]))
    if d_core <= 0:
        return {
            "id": "vu_morphology",
            "title": "Transit Shape (V-like vs. U-like Morphology)",
            "status": STATUS_NOT_COMPUTABLE,
            "value": None,
            "unit": "ratio",
            "summary": "Folded inner-core median flux shows no positive transit dip (depth ≤ 0).",
            "method_formula": "wing_to_core_ratio = median_depth_wing / median_depth_core.",
            "observations_used": {"inner_core_cadences": n_core, "wing_cadences": n_wing},
            "data_availability": "No detectable net dip in folded core.",
            "limitations": "Shallow or ephemeris-mismatched signals yield unstable ratios.",
        }
    ratio = d_wing / d_core
    return {
        "id": "vu_morphology",
        "title": "Transit Shape (V-like vs. U-like Morphology)",
        "status": STATUS_AVAILABLE,
        "value": {
            "wing_to_core_depth_ratio": _round_or_none(ratio, 3),
            "inner_core_depth_ppm": _round_or_none(d_core * 1e6, 1),
            "wing_depth_ppm": _round_or_none(d_wing * 1e6, 1),
        },
        "unit": "ratio",
        "summary": f"Wing/core depth ratio = {ratio:.3f} (inner={d_core*1e6:.1f} ppm, wing={d_wing*1e6:.1f} ppm).",
        "method_formula": "wing_to_core = -median(rel_flux[0.25<|t|/Tdur≤0.5]) / -median(rel_flux[|t|/Tdur≤0.25]).",
        "observations_used": {"inner_core_cadences": n_core, "wing_cadences": n_wing},
        "data_availability": "Computed on unbinned folded clean cadences.",
        "limitations": "Long-cadence 29.4-min smearing flattens ingress/egress; V-shaped dips do NOT prove an eclipsing binary.",
    }


def compute_ingress_egress_diagnostic(
    time_clean: np.ndarray,
    rel_flux: np.ndarray,
    epoch_bkjd: float,
    period_days: float,
    duration_days: float,
    min_limb_cadences: int = 5,
) -> dict[str, Any]:
    phase = compute_folded_phase_days(time_clean, epoch_bkjd, period_days)
    ing_m = (phase >= -0.50 * duration_days) & (phase < -0.15 * duration_days)
    egr_m = (phase > 0.15 * duration_days) & (phase <= 0.50 * duration_days)
    n_ing, n_egr = int(ing_m.sum()), int(egr_m.sum())
    if n_ing < min_limb_cadences or n_egr < min_limb_cadences:
        return {
            "id": "ingress_egress_symmetry",
            "title": "Ingress / Egress Symmetry",
            "status": STATUS_INSUFFICIENT,
            "value": None,
            "unit": "ppm",
            "summary": f"Insufficient limb coverage (ingress={n_ing}, egress={n_egr}; need ≥{min_limb_cadences} each).",
            "method_formula": "ingress = [-0.50, -0.15]·Tdur; egress = [+0.15, +0.50]·Tdur; asym = |med_ing - med_egr| × 1e6.",
            "observations_used": {"ingress_cadences": n_ing, "egress_cadences": n_egr},
            "data_availability": "Actual cadence sampling does not meet minimum limb threshold.",
            "limitations": "Long-cadence integration time smears short ingress/egress wings.",
        }

    med_ing, sig_ing = compute_robust_sigma(rel_flux[ing_m])
    med_egr, sig_egr = compute_robust_sigma(rel_flux[egr_m])
    asym_ppm = abs(med_ing - med_egr) * 1e6
    se = math.sqrt((sig_ing * 1e6) ** 2 / max(n_ing, 1) + (sig_egr * 1e6) ** 2 / max(n_egr, 1))
    z = (asym_ppm / se) if se > 0 else None

    return {
        "id": "ingress_egress_symmetry",
        "title": "Ingress / Egress Symmetry",
        "status": STATUS_AVAILABLE,
        "value": {
            "ingress_depth_ppm": _round_or_none(-med_ing * 1e6, 1),
            "egress_depth_ppm": _round_or_none(-med_egr * 1e6, 1),
            "abs_asymmetry_ppm": _round_or_none(asym_ppm, 1),
            "approx_z_ratio": _round_or_none(z, 2),
        },
        "unit": "ppm",
        "summary": f"Ingress={-med_ing*1e6:.1f} ppm vs. Egress={-med_egr*1e6:.1f} ppm (|Δ|={asym_ppm:.1f} ppm).",
        "method_formula": "asym = |median(rel_flux_ingress) - median(rel_flux_egress)| × 1e6 across ±[0.15, 0.50]·Tdur.",
        "observations_used": {"ingress_cadences": n_ing, "egress_cadences": n_egr},
        "data_availability": "Computed from actual folded cadence sampling.",
        "limitations": "Stellar activity, spots, or asymmetric blends can introduce limb asymmetry.",
    }


class FPDiagnosticsServiceV2:
    """Computes read-only heuristic false-positive diagnostic indicators."""

    def __init__(self, lightcurve_service: LightCurveServiceV2) -> None:
        self.lc_service = lightcurve_service

    def run_diagnostics(
        self,
        identifier: str,
        track: Optional[str] = None,
        policy: str = "default_policyB",
    ) -> dict[str, Any]:
        target_info = self.lc_service.resolve_target(identifier, track=track)
        allowed = TRACK_ALLOWED_POLICIES[target_info["track"]]
        if policy not in allowed:
            raise InvalidLabParameterError(
                f"Policy '{policy}' not supported for {target_info['track']}. Allowed: {sorted(allowed)}."
            )
        qpol, spol = allowed[policy]
        qp = QUALITY_POLICIES[qpol]
        bitmask_val = int(qp["bitmask_value"])

        bundle = self.lc_service.load_raw_bundle(target_info)
        meta = bundle["meta"]
        arr = bundle["arrays"]

        cfg = dict(DEFAULT_CONFIG)
        cfg["quality_bitmask_name"] = qp["name"]
        cfg["quality_bitmask_value"] = bitmask_val
        cfg["sibling_policy"] = spol

        cleaned, cons, diag = clean_lightcurve_v2(
            arr["time_bkjd"],
            arr["pdcsap_flux"],
            arr["pdcsap_flux_err"],
            arr["sap_quality"],
            arr["quarter"],
            cfg,
            bitmask_val,
        )

        ct = cleaned["time_bkjd"]
        cf = cleaned["flux"]
        cq = cleaned["sap_quality"]
        raw_t = arr["time_bkjd"]
        raw_f = arr["pdcsap_flux"]
        raw_q = arr["sap_quality"]

        period = meta.get("koi_period")
        epoch_bkjd = meta.get("koi_time0bk")
        duration_hr = meta.get("koi_duration")
        ephem_ok = (
            period is not None and np.isfinite(float(period)) and float(period) > 0
            and epoch_bkjd is not None and np.isfinite(float(epoch_bkjd))
            and duration_hr is not None and np.isfinite(float(duration_hr)) and float(duration_hr) > 0
        )

        indicators: list[dict[str, Any]] = []
        core_q_counts: dict[str, int] = {}
        epochs_predicted = 0

        if ephem_ok and len(ct) > 0:
            p_d = float(period)
            t0 = float(epoch_bkjd)
            dur_d = float(duration_hr) / 24.0
            ph = compute_folded_phase_days(ct, t0, p_d)
            oot_m = np.abs(ph) > (0.75 * dur_d)
            oot_med, oot_sig = compute_robust_sigma(cf[oot_m]) if oot_m.sum() >= 10 else compute_robust_sigma(cf)
            rel_f = (cf / oot_med) - 1.0 if (np.isfinite(oot_med) and oot_med > 0) else np.zeros_like(cf)

            indicators.append(compute_odd_even_diagnostic(ct, rel_f, t0, p_d, dur_d))
            indicators.append(compute_secondary_eclipse_diagnostic(ct, rel_f, t0, p_d, dur_d))
            indicators.append(compute_vu_morphology_diagnostic(ct, rel_f, t0, p_d, dur_d))
            indicators.append(compute_ingress_egress_diagnostic(ct, rel_f, t0, p_d, dur_d))

            # 5. Out-of-transit variability
            oot_sig_ppm = (oot_sig / oot_med) * 1e6 if (np.isfinite(oot_med) and oot_med > 0 and np.isfinite(oot_sig)) else None
            in_m = np.abs(ph) <= (0.5 * dur_d)
            tr_dip_ppm = float(-np.median(rel_f[in_m]) * 1e6) if in_m.sum() >= 2 else None
            snr_cad = (tr_dip_ppm / oot_sig_ppm) if (tr_dip_ppm is not None and oot_sig_ppm and oot_sig_ppm > 0) else None
            indicators.append(
                {
                    "id": "oot_variability",
                    "title": "Out-of-Transit Variability",
                    "status": STATUS_AVAILABLE if oot_sig_ppm is not None else STATUS_INSUFFICIENT,
                    "value": {
                        "oot_sigma_mad_ppm": _round_or_none(oot_sig_ppm, 1),
                        "folded_transit_dip_ppm": _round_or_none(tr_dip_ppm, 1),
                        "single_cadence_depth_to_sigma": _round_or_none(snr_cad, 2),
                    },
                    "unit": "ppm",
                    "summary": f"OOT MAD scatter = {oot_sig_ppm:.1f} ppm (single-cadence dip/σ = {snr_cad:.2f})." if (oot_sig_ppm is not None and snr_cad is not None) else "OOT scatter computed.",
                    "method_formula": "oot = |phase| > 0.75·Tdur; σ_MAD = 1.4826 × median(|f - med|) / med × 1e6.",
                    "observations_used": {"oot_cadences": int(oot_m.sum()), "in_transit_cadences": int(in_m.sum())},
                    "data_availability": "Uses cleaned observations outside 0.75·Tdur.",
                    "limitations": "High scatter can indicate genuine stellar variability/flares, not necessarily a false positive.",
                }
            )

            # 6. Sibling KOI overlap across all predicted epochs
            hw = compute_window_half_width(p_d, float(duration_hr), cfg)
            siblings = self.lc_service.get_siblings_for_target(int(target_info["kepid"]))
            other_sibs = [s for s in siblings if str(s["kepoi_name"]).strip() != target_info["kepoi_name"]]
            if hw is not None:
                pred = compute_predicted_transits(float(ct[0]), float(ct[-1]), t0, p_d)
                epochs_predicted = len(pred)
                core_ov = buf_ov = oot_ov = any_ov = 0
                ov_names: set[str] = set()
                for _, t_c in pred:
                    lo = int(np.searchsorted(ct, t_c - hw, side="left"))
                    hi = int(np.searchsorted(ct, t_c + hw, side="right"))
                    sm, _ = analyze_sibling_contamination(
                        ct[lo:hi], t_c, dur_d, hw, target_info["kepoi_name"], target_info["koi_disposition"], siblings
                    )
                    if sm["has_sibling_any_overlap"]:
                        any_ov += 1
                    if sm["sibling_core_overlap"]:
                        core_ov += 1
                    if sm["sibling_buffer_overlap"]:
                        buf_ov += 1
                    if sm["sibling_oot_overlap"]:
                        oot_ov += 1
                    if sm["sibling_overlap_names"]:
                        ov_names.update(sm["sibling_overlap_names"].split("|"))
                indicators.append(
                    {
                        "id": "sibling_koi_overlap",
                        "title": "Sibling-KOI Transit Overlap",
                        "status": STATUS_AVAILABLE,
                        "value": {
                            "other_sibling_kois_on_star": len(other_sibs),
                            "predicted_epochs_checked": epochs_predicted,
                            "epochs_any_overlap": any_ov,
                            "epochs_core_overlap": core_ov,
                            "epochs_buffer_overlap": buf_ov,
                            "epochs_oot_overlap": oot_ov,
                            "overlapping_koi_names": sorted(ov_names),
                        },
                        "unit": "epochs",
                        "summary": f"{len(other_sibs)} sibling KOI(s); {core_ov} core, {buf_ov} buffer, {oot_ov} OOT overlaps across {epochs_predicted} epochs.",
                        "method_formula": "Reuses analyze_sibling_contamination() on [t_mid-hw, t_mid+hw] with core ±0.5·Tdur and buffer ±0.75·Tdur.",
                        "observations_used": {"predicted_epochs": epochs_predicted, "sibling_kois": len(other_sibs)},
                        "data_availability": "Uses full frozen cumulative KOI sibling map (includes CANDIDATE siblings).",
                        "limitations": "Checks known catalogued KOIs only; uncatalogued eclipsing companions are invisible to this test.",
                    }
                )
            else:
                indicators.append(
                    {
                        "id": "sibling_koi_overlap",
                        "title": "Sibling-KOI Transit Overlap",
                        "status": STATUS_NOT_COMPUTABLE,
                        "value": None,
                        "unit": "epochs",
                        "summary": "Extraction window geometry invalid for this period/duration pair.",
                        "method_formula": "compute_window_half_width(P, Tdur, DEFAULT_CONFIG).",
                        "observations_used": {"sibling_kois": len(other_sibs)},
                        "data_availability": "Geometry helper returned None.",
                        "limitations": "Cannot define core/buffer/OOT intervals without valid window half-width.",
                    }
                )

            # Collect transit-core quality bit counts.
            q_core = cq[in_m].astype(np.int64, copy=False)
            for b in KNOWN_BITS:
                cnt = int(((q_core & b) != 0).sum())
                if cnt > 0:
                    core_q_counts[KeplerQualityFlags.STRINGS[b]] = cnt
        else:
            for iid, title in [
                ("odd_even_depth", "Odd / Even Transit Depth Comparison"),
                ("secondary_eclipse", "Secondary Eclipse / Phase-0.5 Dip Search"),
                ("vu_morphology", "Transit Shape (V-like vs. U-like Morphology)"),
                ("ingress_egress_symmetry", "Ingress / Egress Symmetry"),
                ("oot_variability", "Out-of-Transit Variability"),
                ("sibling_koi_overlap", "Sibling-KOI Transit Overlap"),
            ]:
                indicators.append(
                    {
                        "id": iid,
                        "title": title,
                        "status": STATUS_NOT_COMPUTABLE,
                        "value": None,
                        "unit": "",
                        "summary": "Missing valid KOI ephemeris (period, epoch, duration) or clean observations.",
                        "method_formula": "Requires finite positive period/duration and finite BKJD epoch.",
                        "observations_used": {},
                        "data_availability": "Ephemeris unavailable.",
                        "limitations": "Never imputed from other targets.",
                    }
                )

        # 7. Missing cadence impact (always computable from raw NPZ)
        n_raw = int(cons["raw_cadences"])
        n_clean = int(cons["clean_cadences"])
        retained_pct = (100.0 * n_clean / n_raw) if n_raw > 0 else 0.0
        indicators.append(
            {
                "id": "missing_cadence_impact",
                "title": "Missing Cadence & Data-Quality Impact",
                "status": STATUS_AVAILABLE,
                "value": {
                    "raw_cadences": n_raw,
                    "clean_cadences": n_clean,
                    "retained_percent": round(retained_pct, 2),
                    "nonfinite_time_removed": int(cons["removed_nonfinite_time"]),
                    "nonfinite_flux_removed": int(cons["removed_nonfinite_flux"]),
                    "quality_bitmask_removed": int(cons["removed_quality_flag"]),
                    "positive_outliers_removed": int(cons["removed_positive_outliers"]),
                    "isolated_negative_glitches_removed": int(cons["removed_isolated_negative_glitches"]),
                },
                "unit": "cadences",
                "summary": f"{n_clean:,} / {n_raw:,} cadences retained ({retained_pct:.2f}%).",
                "method_formula": "Sequential mutually exclusive removal stages from raw lossless DR25 NPZ archive.",
                "observations_used": {"raw_cadences": n_raw, "clean_cadences": n_clean},
                "data_availability": "Full raw lossless NPZ array available.",
                "limitations": "NaN timestamps overlap with Kepler quality flags and exit in Stage 1 to prevent double counting.",
            }
        )

        # 8. Exact Kepler quality-flag density (always computable from sap_quality array)
        raw_nz = int((raw_q != 0).sum())
        clean_nz = int((cq != 0).sum())
        raw_bit_named = {
            KeplerQualityFlags.STRINGS[b]: int(((raw_q.astype(np.int64) & b) != 0).sum())
            for b in KNOWN_BITS
            if int(((raw_q.astype(np.int64) & b) != 0).sum()) > 0
        }
        indicators.append(
            {
                "id": "quality_flag_density",
                "title": "Kepler SAP_QUALITY Flag Density",
                "status": STATUS_AVAILABLE,
                "value": {
                    "bitmask_policy": qp["name"],
                    "bitmask_value": bitmask_val,
                    "raw_nonzero_quality_cadences": raw_nz,
                    "raw_nonzero_quality_pct": round(100.0 * raw_nz / max(n_raw, 1), 2),
                    "clean_nonzero_quality_cadences": clean_nz,
                    "clean_nonzero_quality_pct": round(100.0 * clean_nz / max(n_clean, 1), 2),
                    "top_raw_flags": raw_bit_named,
                    "transit_core_flags_clean": core_q_counts,
                },
                "unit": "cadences",
                "summary": f"Raw nonzero quality = {raw_nz:,} ({100.0*raw_nz/max(n_raw,1):.2f}%); surviving clean = {clean_nz:,}.",
                "method_formula": "Exact bitwise AND against official KeplerQualityFlags.STRINGS; non-zero flags preserved without inferring unstated defects.",
                "observations_used": {"raw_cadences": n_raw, "clean_cadences": n_clean},
                "data_availability": "Exact int32 SAP_QUALITY column preserved in raw DR25 NPZ.",
                "limitations": "Individual quality flags overlap on the same cadence; per-bit sums exceed total flagged rows.",
            }
        )

        return {
            "target": {
                "track": target_info["track"],
                "kepid": target_info["kepid"],
                "kepoi_name": target_info["kepoi_name"],
                "koi_disposition": target_info["koi_disposition"],
                "split": target_info["split"],
                "policy": policy,
                "quality_bitmask_name": qp["name"],
                "quality_bitmask_value": bitmask_val,
            },
            "headline_classification_notice": (
                "Heuristic astrophysical screening indicators — not confirmed false-positive classifications."
            ),
            "indicators": indicators,
            "unavailable_external_diagnostics": UNAVAILABLE_EXTERNAL_DIAGNOSTICS,
            "label_provenance": "cumulative koi_disposition (unverified_cumulative_vs_dr25)",
        }
