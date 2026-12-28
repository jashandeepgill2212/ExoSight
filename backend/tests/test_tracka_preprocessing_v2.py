"""Isolated Stage 3 v2 tests: conservation, overlap, quality masks, sibling policies, & v1 parity."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import DEFAULT_CONFIG  # noqa: E402
from ml.training.preprocess_lightcurves_v2 import (  # noqa: E402
    DEFAULT_BITMASK,
    HARD_BITMASK,
    MATRIX_RUNS,
    OUTPUT_ROOT,
    REMOVAL_KEYS,
    analyze_sibling_contamination,
    clean_lightcurve_v2,
)

PROVENANCE_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
SPLIT_REF_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
V1_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def test_stage3_matrix_outputs_exist_and_conserve_cadences() -> None:
    for run_name, _, _ in MATRIX_RUNS:
        run_dir = OUTPUT_ROOT / run_name
        rep_path = run_dir / "preprocessing_report_v2.json"
        assert rep_path.is_file(), f"Missing {rep_path}"
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        assert rep["conservation_exact_passed"] is True

        # Global exact conservation equation.
        c = rep["conservation_totals"]
        total_removed = sum(c[k] for k in REMOVAL_KEYS)
        assert c["raw_cadences"] == 6507462
        assert c["raw_cadences"] - total_removed == c["clean_cadences"]

        # Per-target exact conservation check across ALL usable targets.
        for trow in rep["target_summary"]:
            tc = trow["conservation"]
            tr = sum(tc[k] for k in REMOVAL_KEYS)
            assert tc["raw_cadences"] - tr == tc["clean_cadences"], f"Target {trow['kepid']} failed conservation"

        # Check all split arrays finite, correct shape, and aligned.
        for sp in ("train", "val", "test"):
            X = np.load(run_dir / f"X_{sp}.npy")
            y = np.load(run_dir / f"y_{sp}.npy")
            m = pd.read_csv(run_dir / f"{sp}_metadata.csv")
            assert X.ndim == 3 and X.shape[1:] == (2, 101)
            assert X.dtype == np.float32 and y.dtype == np.int64
            assert len(X) == len(y) == len(m)
            assert np.all(np.isfinite(X)) and np.all(np.isfinite(y))
            assert set(np.unique(y).tolist()).issubset({0, 1})
            assert np.array_equal(y, m["label"].to_numpy())


def test_overlap_diagnostics_exact_inclusion_exclusion() -> None:
    rep = json.loads((OUTPUT_ROOT / "default_policyA" / "preprocessing_report_v2.json").read_text(encoding="utf-8"))
    for key in ("overlap_nonfinite_time_vs_default_bitmask", "overlap_nonfinite_time_vs_hard_bitmask"):
        ov = rep["diagnostics"][key]
        # Inclusion-exclusion identity: |A u B| = |A| + |B| - |A n B|
        assert ov["union_nonfinite_time_or_bitmask"] == (
            ov["nonfinite_time_count"]
            + ov["bitmask_flagged_raw_count"]
            - ov["intersection_nonfinite_time_and_bitmask"]
        )
        # Partition identity: |A u B| = |A \ B| + |B \ A| + |A n B|
        assert ov["union_nonfinite_time_or_bitmask"] == (
            ov["nonfinite_time_only"]
            + ov["bitmask_flagged_finite_time_only"]
            + ov["intersection_nonfinite_time_and_bitmask"]
        )


def test_default_policyA_matches_frozen_v1_windows_and_arrays() -> None:
    # Sanity check: running lossless raw FITS through DEFAULT_BITMASK + Policy A
    # must match frozen v1 outputs (exact same windows, exact same splits, near-identical tensors).
    for sp in ("train", "val", "test"):
        X_v1 = np.load(V1_PROCESSED_DIR / f"X_{sp}.npy")
        y_v1 = np.load(V1_PROCESSED_DIR / f"y_{sp}.npy")
        m_v1 = pd.read_csv(V1_PROCESSED_DIR / f"{sp}_metadata.csv")

        X_v2 = np.load(OUTPUT_ROOT / "default_policyA" / f"X_{sp}.npy")
        y_v2 = np.load(OUTPUT_ROOT / "default_policyA" / f"y_{sp}.npy")
        m_v2 = pd.read_csv(OUTPUT_ROOT / "default_policyA" / f"{sp}_metadata.csv")

        assert X_v2.shape == X_v1.shape
        assert np.array_equal(y_v2, y_v1)
        assert list(m_v2["kepid"]) == list(m_v1["kepid"])
        assert list(m_v2["epoch_index"]) == list(m_v1["epoch_index"])
        assert np.allclose(X_v2, X_v1, atol=1e-5, rtol=1e-5)


def test_sibling_policies_enforce_expected_invariants() -> None:
    for run_name in ("default_policyA", "default_policyB", "default_policyC", "default_policyD", "hard_policyB"):
        frames = [
            pd.read_csv(OUTPUT_ROOT / run_name / f"{sp}_metadata.csv")
            for sp in ("train", "val", "test")
        ]
        m = pd.concat(frames, ignore_index=True)
        if run_name in ("default_policyB", "hard_policyB"):
            assert int(m["sibling_core_overlap"].sum()) == 0
        elif run_name == "default_policyC":
            assert int(m["sibling_core_overlap"].sum()) == 0
            assert int(m["sibling_buffer_overlap"].sum()) == 0
        elif run_name == "default_policyD":
            assert int(m["has_sibling_any_overlap"].sum()) == 0
        else:
            # Policy A keeps core-overlapping windows and applies zero OOT sibling masking.
            assert int(m["sibling_core_overlap"].sum()) > 0
            assert int((m["sibling_oot_cadences_excluded_from_baseline"] > 0).sum()) == 0


def test_target_own_transit_core_never_masked_by_sibling_analyzer() -> None:
    # Synthetic unit test: place a sibling transit DIRECTLY ON TOP of target midpoint.
    t_center = 100.0
    duration_days = 0.20  # 4.8 hr
    half_width = 0.80
    t_win = np.linspace(t_center - half_width, t_center + half_width, 81)
    siblings = [
        {
            "kepoi_name": "K00001.02",
            "koi_disposition": "CANDIDATE",
            "koi_period": 10.0,
            "koi_time0bk": 100.0,
            "koi_duration": 4.8,
        }
    ]
    meta, sib_mask = analyze_sibling_contamination(
        t_win, t_center, duration_days, half_width, "K00001.01", "CONFIRMED", siblings
    )
    assert meta["sibling_core_overlap"] is True
    assert meta["sibling_diff_disp"] is True
    core_mask = np.abs(t_win - t_center) <= (0.5 * duration_days)
    assert not np.any(sib_mask & core_mask), "Target KOI's own transit core must NEVER be masked!"


def test_invalid_err_sanitized_without_dropping_cadences_and_dup_quality_or() -> None:
    t = np.array([10.0, 10.0, 10.02, 10.04, np.nan], dtype=np.float64)
    f = np.array([100.0, 102.0, 101.0, 0.0, 100.0], dtype=np.float64)
    e = np.array([1.0, -0.5, np.nan, 1.0, 1.0], dtype=np.float64)
    q = np.array([0, 128, 8192, 0, 65536], dtype=np.int32)
    qr = np.array([1, 1, 1, 1, 1], dtype=np.int16)

    cleaned, cons, diag = clean_lightcurve_v2(t, f, e, q, qr, DEFAULT_CONFIG, DEFAULT_BITMASK)
    # Stage 1 removes row 4 (NaN time), Stage 3 removes row 3 (flux==0), Stage 5 collapses rows 0+1.
    assert cons["raw_cadences"] == 5
    assert cons["removed_nonfinite_time"] == 1
    assert cons["removed_nonpositive_flux"] == 1
    assert cons["duplicate_timestamp_groups"] == 1
    assert cons["removed_duplicate_timestamps"] == 1
    assert cons["clean_cadences"] == 2
    assert diag["invalid_flux_err_sanitized"] == 2
    # Bitwise OR preserves bit 128 on collapsed duplicate group.
    assert int(cleaned["sap_quality"][0]) == 128
    assert int(cleaned["sap_quality"][1]) == 8192
    assert math.isnan(float(cleaned["flux_err"][1]))

    # Under HARD_BITMASK, row 4 (NaN time) leaves in Stage 1, row 3 (flux==0) in Stage 3,
    # and rows 1 (bit 128) + 2 (bit 8192) leave in Stage 4 -> row 0 (q=0) survives.
    cleaned_h, cons_h, _ = clean_lightcurve_v2(t, f, e, q, qr, DEFAULT_CONFIG, HARD_BITMASK)
    assert cons_h["removed_nonfinite_time"] == 1
    assert cons_h["removed_nonpositive_flux"] == 1
    assert cons_h["removed_quality_flag"] == 2
    assert cons_h["clean_cadences"] == 1
    assert len(cleaned_h["time_bkjd"]) == 1


def test_exact_v1_split_assignments_and_zero_leakage() -> None:
    ref = json.loads(SPLIT_REF_PATH.read_text(encoding="utf-8"))
    for run_name, _, _ in MATRIX_RUNS:
        run_dir = OUTPUT_ROOT / run_name
        tr = set(pd.read_csv(run_dir / "train_metadata.csv")["kepid"].astype(int))
        va = set(pd.read_csv(run_dir / "val_metadata.csv")["kepid"].astype(int))
        te = set(pd.read_csv(run_dir / "test_metadata.csv")["kepid"].astype(int))
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert tr.issubset(set(ref["train_kepids"]))
        assert va.issubset(set(ref["val_kepids"]))
        assert te.issubset(set(ref["test_kepids"]))
        assert 8367298 not in (tr | va | te)


def test_protected_v1_hashes_unchanged() -> None:
    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    for rel, exp in prov["v1_reference_hashes_sha256"].items():
        assert _sha256_upper(PROJECT_ROOT / rel) == exp, f"Protected v1 file changed: {rel}"
