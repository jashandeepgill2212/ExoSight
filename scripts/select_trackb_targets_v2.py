"""ExoSight — Stage B1: Track B Offline Target-Uniform Selector & Ledger.

Protocol: ExoSight-TrackB-v2.0-FROZEN
Mode: Strictly offline. Zero network calls, zero FITS access, zero preprocessing,
      zero model training. Refuses to overwrite existing output files.

Deterministic RNG specification:
- Single numpy PCG64 generator: rng = np.random.default_rng(star_seed) (default 2026).
- Pool lists sorted ascending by integer kepid before permutation:
    1. conf_order = rng.permutation(conf_kepids_sorted)   # 1,879 stars
    2. fp_order   = rng.permutation(fp_kepids_sorted)     # 4,293 stars
- Ranks 1..150 within each class are primary candidates; ranks 151+ are backups.
- Split assignment (210 train / 45 val / 45 test) sorts the 300 primary stars
  ascending by kepid, then uses sklearn StratifiedShuffleSplit:
    1. train (210) vs temp (90), random_state=split_seed (2026)
    2. val (45) vs test (45) from temp, random_state=split_seed + 1 (2027)
- No volatile wall-clock timestamps are written into output files so repeated runs
  on unchanged inputs produce byte-for-byte identical SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import (  # noqa: E402
    DEFAULT_CONFIG,
    compute_window_half_width,
)

CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
EXPECTED_CATALOG_SHA256 = "D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071"
EXPECTED_CATALOG_ROWS = 9564
EXPECTED_UNIQUE_KEPIDS = 8214
EXPECTED_CONF_POOL = 1879
EXPECTED_FP_POOL = 4293
FROZEN_CATALOG_RETRIEVAL_UTC = "2026-12-26T09:19:01.789459+00:00"

TRACKA_PROVENANCE_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
)
TRACKA_SPLIT_REF_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "metadata_v2" / "trackB"

FROZEN_STAR_SEED = 2026
FROZEN_SPLIT_SEED = 2026
PER_CLASS_PRIMARY = 150
PROTOCOL_ID = "ExoSight-TrackB-v2.0-FROZEN"

EXPECTED_OUTPUT_FILES = (
    "selection_queue_v2.csv",
    "trackB_selection_ledger.csv",
    "trackB_split_reference_v2.json",
    "trackB_cohort_balance_v2.json",
    "trackB_selection_manifest_v2.json",
)

LEDGER_COLUMNS = [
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
    "download_status",
    "available_quarters",
    "usable_windows",
    "failure_stage",
    "failure_reason",
    "final_inclusion_status",
    "star_seed",
]

PERIOD_BINS: list[tuple[str, float, float]] = [
    ("<10", 0.0, 10.0),
    ("10-100", 10.0, 100.0),
    ("100-365", 100.0, 365.0),
    (">365", 365.0, float("inf")),
]


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def classify_window_regime(
    period_days: float,
    duration_hours: float,
    hw_days: float,
    cfg: dict[str, Any],
) -> str:
    """Numerically robust classification of extraction window half-width regime."""
    duration_days = duration_hours / 24.0
    four_dur = float(cfg["window_half_width_durations"]) * duration_days
    floor_d = float(cfg["min_window_half_width_days"])
    cap_d = float(cfg["max_window_half_width_period_frac"]) * period_days

    if four_dur < floor_d and math.isclose(hw_days, floor_d, rel_tol=1e-9, abs_tol=1e-12):
        return "floor_0.20d"
    if four_dur > cap_d and math.isclose(hw_days, cap_d, rel_tol=1e-9, abs_tol=1e-12):
        return "period_cap_0.48P"
    if math.isclose(hw_days, four_dur, rel_tol=1e-9, abs_tol=1e-12):
        return "uncapped_4x_tdur"
    return "other"


def select_representative_koi_r1(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Frozen R1 rule: prefer uncapped 4xT_dur regime, then lexicographically smallest kepoi_name."""
    if not candidates:
        raise ValueError("Cannot select representative KOI from empty candidate list.")
    return min(
        candidates,
        key=lambda rec: (0 if rec["window_regime"] == "uncapped_4x_tdur" else 1, rec["kepoi_name"]),
    )


def _summary_stats(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "count": int(len(arr)),
        "min": round(float(np.min(arr)), 6),
        "q25": round(float(q25), 6),
        "median": round(float(med), 6),
        "q75": round(float(q75), 6),
        "iqr": round(float(q75 - q25), 6),
        "max": round(float(np.max(arr)), 6),
    }


def _period_bin_counts(periods: list[float] | np.ndarray) -> dict[str, int]:
    arr = np.asarray(periods, dtype=np.float64)
    out: dict[str, int] = {}
    for label, lo, hi in PERIOD_BINS:
        if math.isinf(hi):
            out[label] = int((arr > lo).sum())
        elif lo == 0.0:
            out[label] = int((arr < hi).sum())
        else:
            out[label] = int(((arr >= lo) & (arr <= hi)).sum())
    return out


def _cohort_profile(df: pd.DataFrame) -> dict[str, Any]:
    regime_counts = {
        str(k): int(v) for k, v in sorted(df["window_regime"].value_counts().items())
    }
    single_n = int((df["multiplicity_full_catalog"] == 1).sum())
    multi_n = int((df["multiplicity_full_catalog"] > 1).sum())
    cand_sib_n = int((df["has_candidate_sibling"] == True).sum())  # noqa: E712
    total_n = int(len(df))
    return {
        "n_stars": total_n,
        "koi_period_days": _summary_stats(df["koi_period_days"].to_numpy()),
        "koi_duration_hours": _summary_stats(df["koi_duration_hours"].to_numpy()),
        "koi_depth_ppm": _summary_stats(df["koi_depth_ppm"].to_numpy()),
        "tdur_over_period": _summary_stats(df["tdur_over_period"].to_numpy()),
        "window_regime_counts": regime_counts,
        "multiplicity": {
            "single_koi": single_n,
            "single_koi_pct": round(single_n / max(total_n, 1) * 100.0, 2),
            "multi_koi": multi_n,
            "multi_koi_pct": round(multi_n / max(total_n, 1) * 100.0, 2),
            "has_candidate_sibling": cand_sib_n,
            "has_candidate_sibling_pct": round(cand_sib_n / max(total_n, 1) * 100.0, 2),
        },
        "period_bins_days": _period_bin_counts(df["koi_period_days"].to_numpy()),
    }


def run_stage_b1(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    star_seed: int = FROZEN_STAR_SEED,
    split_seed: int = FROZEN_SPLIT_SEED,
    per_class: int = PER_CLASS_PRIMARY,
) -> dict[str, Any]:
    # 0. Refuse to overwrite any existing output files.
    if output_dir.exists():
        existing = [fn for fn in EXPECTED_OUTPUT_FILES if (output_dir / fn).exists()]
        if existing:
            raise FileExistsError(
                f"Refusing to overwrite existing Stage B1 output(s) in {output_dir}: {existing}"
            )

    # 1. Verify frozen source catalogue & Track A references before processing.
    cat_sha_before = _sha256_upper(CATALOG_PATH)
    if cat_sha_before != EXPECTED_CATALOG_SHA256:
        raise RuntimeError(
            f"Catalogue SHA-256 mismatch: got {cat_sha_before}, expected {EXPECTED_CATALOG_SHA256}"
        )

    tracka_prov = json.loads(TRACKA_PROVENANCE_PATH.read_text(encoding="utf-8"))
    for rel, exp_hash in tracka_prov["v1_reference_hashes_sha256"].items():
        actual = _sha256_upper(PROJECT_ROOT / rel)
        if actual != exp_hash:
            raise RuntimeError(f"Protected v1 artifact hash mismatch: {rel}")

    tracka_ref = json.loads(TRACKA_SPLIT_REF_PATH.read_text(encoding="utf-8"))
    tracka_all = (
        set(int(k) for k in tracka_ref["train_kepids"])
        | set(int(k) for k in tracka_ref["val_kepids"])
        | set(int(k) for k in tracka_ref["test_kepids"])
        | {int(e["kepid"]) for e in tracka_ref["excluded"]}
    )
    if len(tracka_all) != 100:
        raise RuntimeError(f"Expected 100 Track A pilot stars, found {len(tracka_all)}")

    # 2. Load and validate catalogue.
    df = pd.read_csv(CATALOG_PATH, comment="#", low_memory=False)
    if len(df) != EXPECTED_CATALOG_ROWS:
        raise RuntimeError(f"Expected {EXPECTED_CATALOG_ROWS} rows, got {len(df)}")

    df["kepid_num"] = pd.to_numeric(df["kepid"], errors="coerce")
    df["kepoi_name"] = df["kepoi_name"].astype(str).str.strip()
    df["koi_disposition"] = df["koi_disposition"].astype(str).str.strip()
    for col in ("koi_period", "koi_time0bk", "koi_duration", "koi_depth"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    unique_kepids = int(df["kepid_num"].nunique())
    if unique_kepids != EXPECTED_UNIQUE_KEPIDS:
        raise RuntimeError(f"Expected {EXPECTED_UNIQUE_KEPIDS} unique KICs, got {unique_kepids}")

    df["kepid"] = df["kepid_num"].astype("int64")
    full_counts = df.groupby("kepid")["kepoi_name"].count().to_dict()
    all_disps_by_star = df.groupby("kepid")["koi_disposition"].apply(set).to_dict()

    # Exact star-level partition.
    raw_conf_stars = {k for k, ds in all_disps_by_star.items() if "CONFIRMED" in ds}
    raw_fp_stars = {k for k, ds in all_disps_by_star.items() if "FALSE POSITIVE" in ds}
    mixed_raw_stars = raw_conf_stars & raw_fp_stars
    cand_only_stars = set(all_disps_by_star.keys()) - (raw_conf_stars | raw_fp_stars)
    pure_conf_raw = raw_conf_stars - mixed_raw_stars
    pure_fp_raw = raw_fp_stars - mixed_raw_stars

    # Check row parameter validity and geometry feasibility using existing helper.
    df["param_ok"] = (
        df["kepid_num"].notna()
        & (df["kepid_num"] > 0)
        & (df["kepid_num"] == np.floor(df["kepid_num"]))
        & (df["kepoi_name"] != "")
        & np.isfinite(df["koi_period"])
        & (df["koi_period"] > 0)
        & np.isfinite(df["koi_time0bk"])
        & np.isfinite(df["koi_duration"])
        & (df["koi_duration"] > 0)
        & np.isfinite(df["koi_depth"])
        & (df["koi_depth"] > 0)
    )

    hw_vals: list[float | None] = []
    regimes: list[str] = []
    for p, d, ok in zip(df["koi_period"], df["koi_duration"], df["param_ok"]):
        if not ok:
            hw_vals.append(None)
            regimes.append("ineligible")
            continue
        hw = compute_window_half_width(float(p), float(d), DEFAULT_CONFIG)
        hw_vals.append(hw)
        if hw is None:
            regimes.append("geometry_rejected")
        else:
            regimes.append(classify_window_regime(float(p), float(d), float(hw), DEFAULT_CONFIG))

    df["hw_days"] = hw_vals
    df["window_regime"] = regimes
    df["geom_ok"] = df["hw_days"].notna()
    df["tdur_over_period"] = (df["koi_duration"] / 24.0) / df["koi_period"]

    # Build eligible representative KOI per pure, Track-A-disjoint star.
    eligible_by_class: dict[str, dict[int, dict[str, Any]]] = {
        "CONFIRMED": {},
        "FALSE POSITIVE": {},
    }
    for cls, pure_raw_set in (("CONFIRMED", pure_conf_raw), ("FALSE POSITIVE", pure_fp_raw)):
        sub = df.loc[
            (df["koi_disposition"] == cls)
            & df["geom_ok"]
            & df["kepid"].isin(pure_raw_set - tracka_all)
        ]
        for kid, grp in sub.groupby("kepid"):
            kepid = int(kid)
            cands: list[dict[str, Any]] = []
            for _, r in grp.iterrows():
                cands.append(
                    {
                        "kepid": kepid,
                        "kepoi_name": str(r["kepoi_name"]),
                        "koi_disposition": cls,
                        "koi_period_days": float(r["koi_period"]),
                        "koi_time0bk": float(r["koi_time0bk"]),
                        "koi_duration_hours": float(r["koi_duration"]),
                        "koi_depth_ppm": float(r["koi_depth"]),
                        "tdur_over_period": float(r["tdur_over_period"]),
                        "hw_days": float(r["hw_days"]),
                        "window_regime": str(r["window_regime"]),
                        "n_feasible_same_class_kois": int(len(grp)),
                    }
                )
            chosen = select_representative_koi_r1(cands)
            chosen["multiplicity_full_catalog"] = int(full_counts[kepid])
            chosen["has_candidate_sibling"] = bool("CANDIDATE" in all_disps_by_star[kepid])
            chosen["all_dispositions_on_target"] = "|".join(sorted(all_disps_by_star[kepid]))
            eligible_by_class[cls][kepid] = chosen

    conf_pool_ids = sorted(eligible_by_class["CONFIRMED"].keys())
    fp_pool_ids = sorted(eligible_by_class["FALSE POSITIVE"].keys())

    # Assert exact frozen pool counts & zero overlap.
    assert len(conf_pool_ids) == EXPECTED_CONF_POOL, f"CONF pool {len(conf_pool_ids)} != {EXPECTED_CONF_POOL}"
    assert len(fp_pool_ids) == EXPECTED_FP_POOL, f"FP pool {len(fp_pool_ids)} != {EXPECTED_FP_POOL}"
    assert set(conf_pool_ids).isdisjoint(set(fp_pool_ids))
    assert set(conf_pool_ids).isdisjoint(tracka_all)
    assert set(fp_pool_ids).isdisjoint(tracka_all)
    assert set(conf_pool_ids).isdisjoint(mixed_raw_stars)
    assert set(fp_pool_ids).isdisjoint(mixed_raw_stars)

    # 3. Generate complete deterministic ordered queues (target-uniform, without replacement).
    rng = np.random.default_rng(star_seed)
    conf_order = [int(k) for k in rng.permutation(np.asarray(conf_pool_ids, dtype=np.int64))]
    fp_order = [int(k) for k in rng.permutation(np.asarray(fp_pool_ids, dtype=np.int64))]

    queue_rows: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []

    for cls, ordered_ids in (("CONFIRMED", conf_order), ("FALSE POSITIVE", fp_order)):
        for rank, kid in enumerate(ordered_ids, start=1):
            rec = eligible_by_class[cls][kid]
            is_primary = rank <= per_class
            queue_role = "primary" if is_primary else "backup"
            queue_rows.append(
                {
                    "draw_rank": rank,
                    "queue_role": queue_role,
                    "kepid": kid,
                    "representative_kepoi": rec["kepoi_name"],
                    "koi_disposition": cls,
                    "multiplicity_full_catalog": rec["multiplicity_full_catalog"],
                    "n_feasible_same_class_kois": rec["n_feasible_same_class_kois"],
                    "has_candidate_sibling": rec["has_candidate_sibling"],
                    "all_dispositions_on_target": rec["all_dispositions_on_target"],
                    "koi_period_days": round(rec["koi_period_days"], 8),
                    "koi_time0bk": round(rec["koi_time0bk"], 8),
                    "koi_duration_hours": round(rec["koi_duration_hours"], 6),
                    "koi_depth_ppm": round(rec["koi_depth_ppm"], 4),
                    "tdur_over_period": round(rec["tdur_over_period"], 8),
                    "window_half_width_days": round(rec["hw_days"], 8),
                    "window_regime": rec["window_regime"],
                    "star_seed": star_seed,
                }
            )
            ledger_rows.append(
                {
                    "draw_rank": rank,
                    "queue_role": queue_role,
                    "original_kepid": kid,
                    "replaced_kepid": "",
                    "kepid": kid,
                    "representative_kepoi": rec["kepoi_name"],
                    "koi_disposition": cls,
                    "multiplicity_full_catalog": rec["multiplicity_full_catalog"],
                    "has_candidate_sibling": rec["has_candidate_sibling"],
                    "koi_period_days": round(rec["koi_period_days"], 8),
                    "download_status": "pending" if is_primary else "unused",
                    "available_quarters": "",
                    "usable_windows": "",
                    "failure_stage": "none",
                    "failure_reason": "",
                    "final_inclusion_status": "pending_acquisition" if is_primary else "unused_backup",
                    "star_seed": star_seed,
                }
            )

    queue_df = pd.DataFrame(queue_rows)
    ledger_df = pd.DataFrame(ledger_rows)[LEDGER_COLUMNS]
    primary_df = queue_df.loc[queue_df["queue_role"] == "primary"].copy()
    assert len(primary_df) == 2 * per_class
    assert queue_df["kepid"].nunique() == EXPECTED_CONF_POOL + EXPECTED_FP_POOL

    # 4. Freeze deterministic 210 / 45 / 45 class-stratified split on the 300 primary stars.
    primary_sorted = primary_df.sort_values("kepid", ascending=True).reset_index(drop=True)
    p_kepids = primary_sorted["kepid"].to_numpy(dtype=np.int64)
    p_labels = (primary_sorted["koi_disposition"] == "CONFIRMED").astype(np.int64).to_numpy()

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=90, random_state=split_seed)
    tr_idx, temp_idx = next(sss1.split(p_kepids, p_labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=split_seed + 1)
    va_rel, te_rel = next(sss2.split(p_kepids[temp_idx], p_labels[temp_idx]))
    va_idx = temp_idx[va_rel]
    te_idx = temp_idx[te_rel]

    split_sets = {
        "train": sorted(int(k) for k in p_kepids[tr_idx]),
        "val": sorted(int(k) for k in p_kepids[va_idx]),
        "test": sorted(int(k) for k in p_kepids[te_idx]),
    }
    assert set(split_sets["train"]).isdisjoint(set(split_sets["val"]))
    assert set(split_sets["train"]).isdisjoint(set(split_sets["test"]))
    assert set(split_sets["val"]).isdisjoint(set(split_sets["test"]))
    assert len(split_sets["train"]) == 210 and len(split_sets["val"]) == 45 and len(split_sets["test"]) == 45

    split_summary: dict[str, Any] = {}
    for sp_name, ids in split_sets.items():
        sdf = primary_sorted.loc[primary_sorted["kepid"].isin(ids)]
        split_summary[sp_name] = {
            "total_stars": int(len(sdf)),
            "confirmed": int((sdf["koi_disposition"] == "CONFIRMED").sum()),
            "false_positive": int((sdf["koi_disposition"] == "FALSE POSITIVE").sum()),
            "single_koi": int((sdf["multiplicity_full_catalog"] == 1).sum()),
            "multi_koi": int((sdf["multiplicity_full_catalog"] > 1).sum()),
            "confirmed_multi_koi": int(
                ((sdf["koi_disposition"] == "CONFIRMED") & (sdf["multiplicity_full_catalog"] > 1)).sum()
            ),
            "false_positive_multi_koi": int(
                ((sdf["koi_disposition"] == "FALSE POSITIVE") & (sdf["multiplicity_full_catalog"] > 1)).sum()
            ),
            "has_candidate_sibling": int((sdf["has_candidate_sibling"] == True).sum()),  # noqa: E712
        }

    # 5. Cohort balance report (selected 150 vs full eligible pool per class).
    balance_report: dict[str, Any] = {
        "schema_version": "2.0",
        "protocol_id": PROTOCOL_ID,
        "track": "Track B",
        "stage": "Stage B1",
        "star_seed": star_seed,
        "representative_koi_rule": "R1 (uncapped 4*T_dur regime first, then lexicographically smallest kepoi_name)",
        "classes": {},
    }
    for cls in ("CONFIRMED", "FALSE POSITIVE"):
        elig_cls = queue_df.loc[queue_df["koi_disposition"] == cls]
        sel_cls = primary_df.loc[primary_df["koi_disposition"] == cls]
        balance_report["classes"][cls] = {
            "full_eligible_pool": _cohort_profile(elig_cls),
            "selected_primary_cohort": _cohort_profile(sel_cls),
        }

    # Write isolated outputs atomically.
    output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = output_dir / "selection_queue_v2.csv"
    ledger_path = output_dir / "trackB_selection_ledger.csv"
    split_path = output_dir / "trackB_split_reference_v2.json"
    balance_path = output_dir / "trackB_cohort_balance_v2.json"
    manifest_path = output_dir / "trackB_selection_manifest_v2.json"

    queue_df.to_csv(queue_path, index=False)
    ledger_df.to_csv(ledger_path, index=False)

    split_payload = {
        "schema_version": "2.0",
        "protocol_id": PROTOCOL_ID,
        "track": "Track B",
        "stage": "Stage B1",
        "status": "frozen_pre_acquisition_and_pre_training",
        "algorithm": "sklearn.model_selection.StratifiedShuffleSplit (70/15/15 on kepids sorted ascending)",
        "split_seed_stage1": split_seed,
        "split_seed_stage2": split_seed + 1,
        "grouping_key": "kepid",
        "summary": split_summary,
        "overlaps": {
            "train_val": 0,
            "train_test": 0,
            "val_test": 0,
            "trackA_overlap": 0,
        },
        "train_kepids": split_sets["train"],
        "val_kepids": split_sets["val"],
        "test_kepids": split_sets["test"],
    }
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")
    balance_path.write_text(json.dumps(balance_report, indent=2), encoding="utf-8")

    # Re-verify source catalogue & protected v1 hashes before writing manifest.
    cat_sha_after = _sha256_upper(CATALOG_PATH)
    assert cat_sha_after == EXPECTED_CATALOG_SHA256
    for rel, exp_hash in tracka_prov["v1_reference_hashes_sha256"].items():
        assert _sha256_upper(PROJECT_ROOT / rel) == exp_hash

    manifest_payload = {
        "schema_version": "2.0",
        "protocol_id": PROTOCOL_ID,
        "track": "Track B",
        "stage": "Stage B1 - Offline Target Selection & Ledger",
        "acquisition_status": "not_started_pending_stage_B2_authorization",
        "source_catalogue": {
            "path": "data/raw/koi_catalog.csv",
            "sha256": cat_sha_after,
            "retrieval_timestamp_utc": FROZEN_CATALOG_RETRIEVAL_UTC,
            "row_count": EXPECTED_CATALOG_ROWS,
            "unique_kepids": EXPECTED_UNIQUE_KEPIDS,
            "source_table": "cumulative",
            "label_column": "koi_disposition",
            "release_alignment_status": "unverified_cumulative_vs_dr25",
        },
        "catalogue_partition_stars": {
            "total_unique_kepids": EXPECTED_UNIQUE_KEPIDS,
            "candidate_only_excluded": len(cand_only_stars),
            "mixed_raw_conf_fp_excluded": len(mixed_raw_stars),
            "pure_confirmed_raw": len(pure_conf_raw),
            "pure_fp_raw": len(pure_fp_raw),
            "trackA_pilot_excluded": len(tracka_all),
            "final_eligible_confirmed_only": len(conf_pool_ids),
            "final_eligible_fp_only": len(fp_pool_ids),
            "final_eligible_total": len(conf_pool_ids) + len(fp_pool_ids),
            "eligible_confirmed_prevalence_pct": round(
                len(conf_pool_ids) / (len(conf_pool_ids) + len(fp_pool_ids)) * 100.0, 2
            ),
        },
        "geometry_config_used": {
            "helper": "ml.training.preprocess_lightcurves.compute_window_half_width",
            "window_half_width_durations": DEFAULT_CONFIG["window_half_width_durations"],
            "min_window_half_width_days": DEFAULT_CONFIG["min_window_half_width_days"],
            "max_window_half_width_period_frac": DEFAULT_CONFIG["max_window_half_width_period_frac"],
            "min_required_half_width_durations": DEFAULT_CONFIG["min_required_half_width_durations"],
        },
        "rng_specification": {
            "generator": "numpy.random.default_rng (PCG64)",
            "star_seed": star_seed,
            "ordering": "sort kepid ascending per class, then permute CONFIRMED-only followed by FALSE POSITIVE-only",
            "split_seed_stage1": split_seed,
            "split_seed_stage2": split_seed + 1,
        },
        "selection_counts": {
            "primary_per_class": per_class,
            "primary_total": 2 * per_class,
            "backup_confirmed": len(conf_pool_ids) - per_class,
            "backup_false_positive": len(fp_pool_ids) - per_class,
            "backup_total": (len(conf_pool_ids) - per_class) + (len(fp_pool_ids) - per_class),
            "representative_rule": "R1 (uncapped 4*T_dur regime first, then lexicographically smallest kepoi_name)",
        },
        "output_hashes_sha256": {
            queue_path.name: _sha256_upper(queue_path),
            ledger_path.name: _sha256_upper(ledger_path),
            split_path.name: _sha256_upper(split_path),
            balance_path.name: _sha256_upper(balance_path),
        },
        "protected_v1_files_verified": len(tracka_prov["v1_reference_hashes_sha256"]),
        "protected_v1_mismatches": 0,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return manifest_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage B1 Track B offline selector & ledger.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--star-seed", type=int, default=FROZEN_STAR_SEED)
    parser.add_argument("--split-seed", type=int, default=FROZEN_SPLIT_SEED)
    parser.add_argument("--per-class", type=int, default=PER_CLASS_PRIMARY)
    args = parser.parse_args()

    manifest = run_stage_b1(
        output_dir=args.output_dir,
        star_seed=args.star_seed,
        split_seed=args.split_seed,
        per_class=args.per_class,
    )
    print("=" * 72)
    print("STAGE B1 — TRACK B OFFLINE SELECTION & LEDGER COMPLETE")
    print("=" * 72)
    p = manifest["catalogue_partition_stars"]
    print(f"Eligible pools : CONF={p['final_eligible_confirmed_only']:,}, FP={p['final_eligible_fp_only']:,} (total={p['final_eligible_total']:,}, prev={p['eligible_confirmed_prevalence_pct']:.2f}%)")
    s = manifest["selection_counts"]
    print(f"Primary / Bkp  : {s['primary_total']} primary ({s['primary_per_class']}/class) | {s['backup_total']:,} backup (C={s['backup_confirmed']:,}, FP={s['backup_false_positive']:,})")
    print(f"Output dir     : {args.output_dir}")
    print("Output SHA-256:")
    for fn, h in manifest["output_hashes_sha256"].items():
        print(f"  {fn:<34}: {h}")
    print(f"  trackB_selection_manifest_v2.json : {_sha256_upper(args.output_dir / 'trackB_selection_manifest_v2.json')}")
    print(f"Protected v1   : {manifest['protected_v1_files_verified']} verified, 0 mismatches")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
