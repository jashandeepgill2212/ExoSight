"""ExoSight — Stage B3: Track B Scientific Preprocessing (3 Frozen Configurations).

Protocol: ExoSight-TrackB-v2.0.1-FROZEN
Configurations:
  - default_policyA : control (DEFAULT_BITMASK=1130799, flag-only sibling handling)
  - default_policyB : primary (DEFAULT_BITMASK=1130799, exclude core sibling overlap,
                      mask sibling cadences in OOT baseline stats ONLY; secondary dips
                      remain in the CNN input tensor)
  - hard_policyB    : exploratory (HARD_BITMASK=1664431, same sibling policy as policyB)

Strict isolation:
- Reuses validated v1/v2 functions from ml.training.preprocess_lightcurves and
  ml.training.preprocess_lightcurves_v2 without modifying either module.
- Reads ONLY data/raw_v2/lightcurves/trackB/, data/metadata_v2/trackB/, and
  read-only data/raw/koi_catalog.csv (for sibling KOI lookup).
- Writes ONLY under data/processed_v2/trackB/<config_name>/.
- Zero model training, zero evaluation, zero downloads, zero split reshuffling,
  zero silent target replacements.
- No volatile wall-clock timestamps inside outputs so repeated runs produce
  byte-for-byte identical SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*tpfmodel submodule is not available.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightkurve")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import (  # noqa: E402
    DEFAULT_CONFIG,
    LABEL_MAP,
    compute_predicted_transits,
    compute_window_half_width,
)
from ml.training.preprocess_lightcurves_v2 import (  # noqa: E402
    DEFAULT_BITMASK,
    KNOWN_BITS,
    QUALITY_POLICIES,
    REMOVAL_KEYS,
    SIBLING_POLICIES,
    _load_sibling_map,
    _overlap_stats,
    analyze_sibling_contamination,
    build_cnn_window_v2,
    clean_lightcurve_v2,
)

CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
EXPECTED_CATALOG_SHA256 = "D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071"
TRACKA_PROV_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
TRACKB_META_DIR = PROJECT_ROOT / "data" / "metadata_v2" / "trackB"
B2_LEDGER_PATH = TRACKB_META_DIR / "trackB_selection_ledger_b2.csv"
B1_SPLIT_PATH = TRACKB_META_DIR / "trackB_split_reference_v2.json"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed_v2" / "trackB"

EXPECTED_B1_HASHES = {
    "selection_queue_v2.csv": "6E3265ECF05DFE4688DC72D97A8192EE74ED35594F0BA04085499E2C1542C7CD",
    "trackB_selection_ledger.csv": "0BA75AC94E520A33238F92A3C6B436AD1E61E6604068F218B3500320768DCD13",
    "trackB_split_reference_v2.json": "9787315C66962E2837B841A4954F2B36BA735C85C6ABBC03D8772A64F666E66B",
    "trackB_cohort_balance_v2.json": "A78AC251F7ACBE6C1074F94A75B47B1F4CF64E41BEE3F047495D604F84FCAD35",
    "trackB_selection_manifest_v2.json": "66662E1ED4BD7EF38064586B59452CB4764D12323A24BD7396311AE7A0E4C06A",
}

TRACKB_RUNS: list[tuple[str, str, str]] = [
    ("default_policyA", "default", "policyA"),
    ("default_policyB", "default", "policyB"),
    ("hard_policyB", "hard", "policyB"),
]

PROTOCOL_ID = "ExoSight-TrackB-v2.0.1-FROZEN"


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _period_bin(p: float) -> str:
    if p < 10.0:
        return "<10"
    if p <= 100.0:
        return "10-100"
    if p <= 365.0:
        return "100-365"
    return ">365"


def _verify_protected() -> None:
    if _sha256_upper(CATALOG_PATH) != EXPECTED_CATALOG_SHA256:
        raise RuntimeError("Catalogue SHA-256 mismatch!")
    for fn, exp in EXPECTED_B1_HASHES.items():
        if _sha256_upper(TRACKB_META_DIR / fn) != exp:
            raise RuntimeError(f"Stage B1 hash mismatch: {fn}")
    prov = json.loads(TRACKA_PROV_PATH.read_text(encoding="utf-8"))
    for rel, exp in prov["v1_reference_hashes_sha256"].items():
        if _sha256_upper(PROJECT_ROOT / rel) != exp:
            raise RuntimeError(f"Protected v1 hash mismatch: {rel}")


def _load_frozen_split() -> dict[int, str]:
    sp = json.loads(B1_SPLIT_PATH.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for k in sp["train_kepids"]:
        out[int(k)] = "train"
    for k in sp["val_kepids"]:
        out[int(k)] = "val"
    for k in sp["test_kepids"]:
        out[int(k)] = "test"
    assert len(out) == 300
    return out


def run_one_trackb_config(
    run_name: str,
    quality_policy: str,
    sibling_policy: str,
    included_df: pd.DataFrame,
    split_lookup: dict[int, str],
    sib_map: dict[int, list[dict[str, Any]]],
    cleaning_cache: dict[tuple[str, int], tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]],
    output_root: Path,
) -> dict[str, Any]:
    qp = QUALITY_POLICIES[quality_policy]
    bitmask_val = int(qp["bitmask_value"])
    cfg = dict(DEFAULT_CONFIG)
    cfg["quality_bitmask_name"] = qp["name"]
    cfg["quality_bitmask_value"] = bitmask_val
    cfg["sibling_policy"] = sibling_policy
    cfg["sibling_policy_description"] = SIBLING_POLICIES[sibling_policy]
    cfg["protocol_id"] = PROTOCOL_ID

    out_dir = output_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    all_windows: list[np.ndarray] = []
    all_labels: list[int] = []
    all_meta_rows: list[dict[str, Any]] = []
    rejected_targets: list[dict[str, Any]] = []
    target_reports: list[dict[str, Any]] = []
    window_rej_reasons: dict[str, int] = {}

    cons_tot: dict[str, int] = {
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
    invalid_err_tot = 0
    clean_nz_q_tot = 0
    empty_ov = _overlap_stats(np.zeros(0, bool), np.zeros(0, np.int32), DEFAULT_BITMASK)
    ov_def_tot = {k: 0 for k in empty_ov}
    ov_hard_tot = {k: 0 for k in empty_ov}
    bit_raw_tot = {str(b): 0 for b in KNOWN_BITS}
    bit_stage3_tot = {str(b): 0 for b in KNOWN_BITS}
    bit_clean_tot = {str(b): 0 for b in KNOWN_BITS}

    # Process deterministically sorted by integer kepid.
    ordered_df = included_df.sort_values("kepid", ascending=True).reset_index(drop=True)

    for _, row in ordered_df.iterrows():
        kepid = int(row["kepid"])
        kepoi = str(row["representative_kepoi"]).strip()
        disp = str(row["koi_disposition"]).strip()
        label = int(LABEL_MAP[disp])
        split_name = split_lookup[kepid]
        mult = int(row["multiplicity_full_catalog"])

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
        for k in cons_tot:
            cons_tot[k] += cons[k]
        invalid_err_tot += int(diag["invalid_flux_err_sanitized"])
        clean_nz_q_tot += int(diag["clean_cadences_with_any_nonzero_quality"])
        for k in ov_def_tot:
            ov_def_tot[k] += int(diag["overlap_nonfinite_time_vs_default_bitmask"][k])
            ov_hard_tot[k] += int(diag["overlap_nonfinite_time_vs_hard_bitmask"][k])
        for bk in bit_raw_tot:
            bit_raw_tot[bk] += int(diag["quality_bit_counts_raw"][bk])
            bit_stage3_tot[bk] += int(diag["quality_bit_counts_stage3_survivors"][bk])
            bit_clean_tot[bk] += int(diag["quality_bit_counts_clean"][bk])

        t_clean = cleaned["time_bkjd"]
        f_clean = cleaned["flux"]
        q_clean = cleaned["sap_quality"]
        period = float(meta["koi_period"])
        epoch_bkjd = float(meta["koi_time0bk"])
        duration_hr = float(meta["koi_duration"])
        depth_ppm = float(meta["koi_depth"])
        duration_days = duration_hr / 24.0

        if len(t_clean) < int(cfg["min_clean_cadences_per_target"]):
            rejected_targets.append(
                {
                    "kepid": kepid,
                    "kepoi_name": kepoi,
                    "disposition": disp,
                    "split": split_name,
                    "koi_period_days": period,
                    "period_bin": _period_bin(period),
                    "multiplicity_full_catalog": mult,
                    "reason": f"insufficient_clean_cadences ({len(t_clean)})",
                }
            )
            continue

        hw = compute_window_half_width(period, duration_hr, cfg)
        if hw is None:
            rejected_targets.append(
                {
                    "kepid": kepid,
                    "kepoi_name": kepoi,
                    "disposition": disp,
                    "split": split_name,
                    "koi_period_days": period,
                    "period_bin": _period_bin(period),
                    "multiplicity_full_catalog": mult,
                    "reason": "window_geometry_invalid_for_period_duration",
                }
            )
            continue

        predicted = compute_predicted_transits(float(t_clean[0]), float(t_clean[-1]), epoch_bkjd, period)
        siblings = sib_map.get(kepid, [])
        usable_candidates: list[tuple[np.ndarray, dict[str, Any]]] = []
        target_rej: dict[str, int] = {}

        for epoch_idx, t_center in predicted:
            lo = int(np.searchsorted(t_clean, t_center - hw, side="left"))
            hi = int(np.searchsorted(t_clean, t_center + hw, side="right"))
            t_win = t_clean[lo:hi]
            f_win = f_clean[lo:hi]
            q_win = q_clean[lo:hi]

            sib_meta, sib_mask = analyze_sibling_contamination(
                t_win, t_center, duration_days, hw, kepoi, disp, siblings
            )
            win, info = build_cnn_window_v2(
                t_win, f_win, q_win, t_center, duration_days, hw,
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
                "koi_depth_ppm_catalog": depth_ppm,
                "multiplicity_full_catalog": mult,
                "has_candidate_sibling": bool(meta.get("has_candidate_sibling", False)),
                "window_regime": str(meta.get("window_regime", "")),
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
                    "split": split_name,
                    "koi_period_days": period,
                    "period_bin": _period_bin(period),
                    "multiplicity_full_catalog": mult,
                    "predicted_transits": len(predicted),
                    "window_rejections": target_rej,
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
                "koi_period_days": period,
                "multiplicity_full_catalog": mult,
                "conservation": cons,
                "invalid_flux_err_sanitized": int(diag["invalid_flux_err_sanitized"]),
                "clean_cadences_with_any_nonzero_quality": int(diag["clean_cadences_with_any_nonzero_quality"]),
                "predicted_transits": len(predicted),
                "usable_windows": len(usable_candidates),
                "selected_windows": len(selected),
                "window_rejections": target_rej,
            }
        )

    # Exact global conservation assertion.
    total_removed = sum(cons_tot[k] for k in REMOVAL_KEYS)
    assert cons_tot["raw_cadences"] - total_removed == cons_tot["clean_cadences"]

    X_all = np.stack(all_windows, axis=0).astype(np.float32)
    y_all = np.asarray(all_labels, dtype=np.int64)
    meta_df = pd.DataFrame(all_meta_rows)

    # Check zero duplicate tensor SHA-256 across DISTINCT targets.
    hash_to_kepids: dict[str, set[int]] = {}
    for i in range(len(X_all)):
        h = hashlib.sha256(X_all[i].tobytes()).hexdigest()
        hash_to_kepids.setdefault(h, set()).add(int(meta_df.loc[i, "kepid"]))
    cross_target_dup_hashes = sum(1 for s in hash_to_kepids.values() if len(s) > 1)

    split_stats: dict[str, Any] = {}
    split_kepids: dict[str, set[int]] = {}
    output_hashes: dict[str, str] = {}
    for sp_name in ("train", "val", "test"):
        mask = (meta_df["split"] == sp_name).to_numpy()
        X_s = X_all[mask]
        y_s = y_all[mask]
        m_s = meta_df.loc[mask].reset_index(drop=True)

        xp = out_dir / f"X_{sp_name}.npy"
        yp = out_dir / f"y_{sp_name}.npy"
        mp = out_dir / f"{sp_name}_metadata.csv"
        np.save(xp, X_s)
        np.save(yp, y_s)
        m_s.to_csv(mp, index=False)
        output_hashes[xp.name] = _sha256_upper(xp)
        output_hashes[yp.name] = _sha256_upper(yp)
        output_hashes[mp.name] = _sha256_upper(mp)

        u_ids = set(m_s["kepid"].astype(int).tolist())
        split_kepids[sp_name] = u_ids
        t_cls = m_s[["kepid", "label"]].drop_duplicates()["label"].value_counts().to_dict()
        t_mult = m_s[["kepid", "multiplicity_full_catalog"]].drop_duplicates()
        split_stats[sp_name] = {
            "unique_targets": len(u_ids),
            "targets_confirmed": int(t_cls.get(1, 0)),
            "targets_false_positive": int(t_cls.get(0, 0)),
            "targets_single_koi": int((t_mult["multiplicity_full_catalog"] == 1).sum()),
            "targets_multi_koi": int((t_mult["multiplicity_full_catalog"] > 1).sum()),
            "total_windows": int(len(y_s)),
            "windows_confirmed": int((y_s == 1).sum()),
            "windows_false_positive": int((y_s == 0).sum()),
            "X_shape": list(X_s.shape),
            "X_bytes": int(xp.stat().st_size),
        }

    ov_tv = len(split_kepids["train"] & split_kepids["val"])
    ov_tt = len(split_kepids["train"] & split_kepids["test"])
    ov_vt = len(split_kepids["val"] & split_kepids["test"])
    assert ov_tv == 0 and ov_tt == 0 and ov_vt == 0

    report: dict[str, Any] = {
        "schema_version": "2.0.1",
        "protocol_id": PROTOCOL_ID,
        "track": "Track B",
        "stage": "Stage B3 - Preprocessing",
        "run_name": run_name,
        "quality_policy": quality_policy,
        "quality_bitmask_name": qp["name"],
        "quality_bitmask_value": bitmask_val,
        "quality_bitmask_hex": qp["bitmask_hex"],
        "sibling_policy": sibling_policy,
        "sibling_policy_description": SIBLING_POLICIES[sibling_policy],
        "targets_input": int(len(ordered_df)),
        "targets_usable": int(len(target_reports)),
        "targets_rejected": int(len(rejected_targets)),
        "rejected_targets": rejected_targets,
        "conservation_equation": (
            "raw_cadences - (removed_nonfinite_time + removed_nonfinite_flux + "
            "removed_nonpositive_flux + removed_quality_flag + removed_duplicate_timestamps + "
            "removed_positive_outliers + removed_isolated_negative_glitches) == clean_cadences"
        ),
        "conservation_exact_passed": True,
        "conservation_totals": cons_tot,
        "diagnostics": {
            "invalid_flux_err_sanitized": invalid_err_tot,
            "clean_cadences_with_any_nonzero_quality": clean_nz_q_tot,
            "overlap_nonfinite_time_vs_default_bitmask": ov_def_tot,
            "overlap_nonfinite_time_vs_hard_bitmask": ov_hard_tot,
            "quality_bit_counts_raw": bit_raw_tot,
            "quality_bit_counts_stage3_survivors": bit_stage3_tot,
            "quality_bit_counts_clean": bit_clean_tot,
        },
        "total_extracted_windows": int(len(y_all)),
        "total_windows_confirmed": int((y_all == 1).sum()),
        "total_windows_false_positive": int((y_all == 0).sum()),
        "cross_target_duplicate_tensor_hashes": cross_target_dup_hashes,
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
    parser = argparse.ArgumentParser(description="Run Stage B3 Track B preprocessing (3 frozen configs).")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--limit-targets", type=int, default=None, help="Optional subset for deterministic testing only.")
    args = parser.parse_args()

    _verify_protected()
    split_lookup = _load_frozen_split()
    b2_ledger = pd.read_csv(B2_LEDGER_PATH)
    included_df = b2_ledger.loc[b2_ledger["final_inclusion_status"] == "included"].copy()
    assert len(included_df) == 300

    if args.limit_targets is not None:
        included_df = included_df.sort_values("kepid").head(args.limit_targets).copy()

    sib_map = _load_sibling_map(CATALOG_PATH)
    cleaning_cache: dict[tuple[str, int], tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]] = {}

    print("=" * 72, flush=True)
    print(f"STAGE B3 — TRACK B PREPROCESSING ({PROTOCOL_ID})", flush=True)
    print("=" * 72, flush=True)
    print(f"Input targets  : {len(included_df)} (from verified Stage B2 lossless archives)", flush=True)
    print(f"Output root    : {args.output_root}", flush=True)
    print("-" * 72, flush=True)

    summary: dict[str, Any] = {
        "schema_version": "2.0.1",
        "protocol_id": PROTOCOL_ID,
        "track": "Track B",
        "stage": "Stage B3 - Summary",
        "runs": {},
    }

    for run_name, qpol, spol in TRACKB_RUNS:
        rep = run_one_trackb_config(
            run_name, qpol, spol, included_df, split_lookup, sib_map, cleaning_cache, args.output_root
        )
        c = rep["conservation_totals"]
        print(
            f"[{run_name:<16}] usable={rep['targets_usable']:>3}/{rep['targets_input']} (rej={rep['targets_rejected']}) | "
            f"win={rep['total_extracted_windows']:>4} (C={rep['total_windows_confirmed']:>4}, FP={rep['total_windows_false_positive']:>4}) | "
            f"clean={c['clean_cadences']:,} | q_rem={c['removed_quality_flag']:,} | "
            f"sib_any={rep['windows_with_sibling_any_overlap']:>3} core={rep['windows_with_sibling_core_overlap']:>2} "
            f"oot_mask={rep['windows_with_sibling_oot_baseline_masked']:>3} | "
            f"core_nzQ={rep['windows_with_core_nonzero_quality']:>4} | cross_dup={rep['cross_target_duplicate_tensor_hashes']}",
            flush=True,
        )
        if rep["rejected_targets"]:
            for rt in rep["rejected_targets"]:
                print(f"   [REJ] KIC {rt['kepid']} ({rt['kepoi_name']}, {rt['disposition']}, {rt['split']}, P={rt['koi_period_days']:.2f}d): {rt['reason']}", flush=True)

        summary["runs"][run_name] = {
            "quality_policy": qpol,
            "quality_bitmask_value": rep["quality_bitmask_value"],
            "sibling_policy": spol,
            "targets_input": rep["targets_input"],
            "targets_usable": rep["targets_usable"],
            "targets_rejected": rep["targets_rejected"],
            "rejected_targets": rep["rejected_targets"],
            "conservation_exact_passed": rep["conservation_exact_passed"],
            "conservation_totals": rep["conservation_totals"],
            "invalid_flux_err_sanitized": rep["diagnostics"]["invalid_flux_err_sanitized"],
            "clean_cadences_with_any_nonzero_quality": rep["diagnostics"]["clean_cadences_with_any_nonzero_quality"],
            "total_windows": rep["total_extracted_windows"],
            "windows_confirmed": rep["total_windows_confirmed"],
            "windows_false_positive": rep["total_windows_false_positive"],
            "cross_target_duplicate_tensor_hashes": rep["cross_target_duplicate_tensor_hashes"],
            "windows_with_sibling_any_overlap": rep["windows_with_sibling_any_overlap"],
            "windows_with_sibling_core_overlap": rep["windows_with_sibling_core_overlap"],
            "windows_with_sibling_buffer_overlap": rep["windows_with_sibling_buffer_overlap"],
            "windows_with_sibling_oot_overlap": rep["windows_with_sibling_oot_overlap"],
            "windows_with_sibling_oot_baseline_masked": rep["windows_with_sibling_oot_baseline_masked"],
            "windows_with_oot_fallback_055": rep["windows_with_oot_fallback_055"],
            "windows_with_nonzero_quality": rep["windows_with_nonzero_quality"],
            "windows_with_core_nonzero_quality": rep["windows_with_core_nonzero_quality"],
            "window_rejection_reasons": rep["window_rejection_reasons"],
            "splits": rep["splits"],
            "output_hashes_sha256": rep["output_hashes_sha256"],
        }

    first_rep = json.loads(
        (args.output_root / TRACKB_RUNS[0][0] / "preprocessing_report_v2.json").read_text(encoding="utf-8")
    )
    summary["overlap_diagnostics_all_300_targets"] = {
        "nonfinite_time_vs_default_bitmask": first_rep["diagnostics"]["overlap_nonfinite_time_vs_default_bitmask"],
        "nonfinite_time_vs_hard_bitmask": first_rep["diagnostics"]["overlap_nonfinite_time_vs_hard_bitmask"],
    }

    (args.output_root / "trackB_stageB3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _verify_protected()
    print("-" * 72, flush=True)
    print(f"Summary saved to: {args.output_root / 'trackB_stageB3_summary.json'}", flush=True)
    print("All catalogue / B1 / v1 protected hashes verified intact.", flush=True)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
