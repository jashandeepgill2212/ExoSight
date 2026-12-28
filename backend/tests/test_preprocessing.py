"""Automated verification tests for Phase 4 scientific preprocessing outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import (  # noqa: E402
    DEFAULT_CONFIG,
    clean_lightcurve,
    compute_predicted_transits,
    compute_window_half_width,
    split_targets_stratified,
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS = ("train", "val", "test")


def _load_split(name: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    X = np.load(PROCESSED_DIR / f"X_{name}.npy")
    y = np.load(PROCESSED_DIR / f"y_{name}.npy")
    meta = pd.read_csv(PROCESSED_DIR / f"{name}_metadata.csv")
    return X, y, meta


def test_required_output_files_exist() -> None:
    expected = [
        "X_train.npy", "y_train.npy", "train_metadata.csv",
        "X_val.npy", "y_val.npy", "val_metadata.csv",
        "X_test.npy", "y_test.npy", "test_metadata.csv",
        "preprocessing_config.json", "preprocessing_report.json",
    ]
    for fn in expected:
        assert (PROCESSED_DIR / fn).is_file(), f"Missing {fn}"


def test_array_dimensions_and_dtypes() -> None:
    cfg = json.loads((PROCESSED_DIR / "preprocessing_config.json").read_text(encoding="utf-8"))
    expected_len = int(cfg["fixed_length_bins"])
    expected_ch = len(cfg["channels"])

    for split in SPLITS:
        X, y, meta = _load_split(split)
        assert X.ndim == 3, f"{split} X must be 3D (N, C, L)"
        assert X.shape[1] == expected_ch
        assert X.shape[2] == expected_len
        assert X.dtype == np.float32
        assert y.ndim == 1
        assert y.dtype == np.int64
        assert X.shape[0] == y.shape[0] == len(meta)
        assert X.shape[0] > 0


def test_all_values_finite() -> None:
    for split in SPLITS:
        X, y, _ = _load_split(split)
        assert np.all(np.isfinite(X)), f"Non-finite values in X_{split}"
        assert np.all(np.isfinite(y)), f"Non-finite values in y_{split}"


def test_label_validity_and_candidate_excluded() -> None:
    for split in SPLITS:
        _, y, meta = _load_split(split)
        assert set(np.unique(y).tolist()).issubset({0, 1})
        assert "CANDIDATE" not in set(meta["koi_disposition"].unique())
        assert np.array_equal(y, meta["label"].to_numpy())
        # Verify consistent mapping from NASA disposition -> binary pilot label.
        expected_map = meta["koi_disposition"].map({"CONFIRMED": 1, "FALSE POSITIVE": 0}).to_numpy()
        assert np.array_equal(y, expected_map)


def test_target_grouping_and_zero_data_leakage() -> None:
    kepid_sets: dict[str, set[int]] = {}
    koi_sets: dict[str, set[str]] = {}
    for split in SPLITS:
        _, _, meta = _load_split(split)
        kepid_sets[split] = set(meta["kepid"].astype(int).tolist())
        koi_sets[split] = set(meta["kepoi_name"].astype(str).tolist())
        assert (meta["split"] == split).all()

    assert kepid_sets["train"].isdisjoint(kepid_sets["val"]), "Train/Val kepid overlap!"
    assert kepid_sets["train"].isdisjoint(kepid_sets["test"]), "Train/Test kepid overlap!"
    assert kepid_sets["val"].isdisjoint(kepid_sets["test"]), "Val/Test kepid overlap!"
    assert koi_sets["train"].isdisjoint(koi_sets["val"]), "Train/Val KOI overlap!"
    assert koi_sets["train"].isdisjoint(koi_sets["test"]), "Train/Test KOI overlap!"
    assert koi_sets["val"].isdisjoint(koi_sets["test"]), "Val/Test KOI overlap!"


def test_split_reproducibility() -> None:
    frames = [pd.read_csv(PROCESSED_DIR / f"{s}_metadata.csv") for s in SPLITS]
    combined = pd.concat(frames, ignore_index=True)
    target_df = (
        combined[["kepid", "kepoi_name", "koi_disposition", "label"]]
        .drop_duplicates(subset=["kepid"])
        .reset_index(drop=True)
    )
    map1 = split_targets_stratified(target_df, seed=42, val_frac=0.15, test_frac=0.15)
    map2 = split_targets_stratified(target_df, seed=42, val_frac=0.15, test_frac=0.15)
    assert map1 == map2
    actual_map = dict(zip(combined["kepid"].astype(int), combined["split"].astype(str)))
    assert map1 == actual_map


def test_epoch_and_period_calculation() -> None:
    # Exact analytic test: epoch 170.5, period 10.0, range [165.0, 201.0]
    transits = compute_predicted_transits(165.0, 201.0, epoch_bkjd=170.5, period_days=10.0)
    assert transits == [
        (0, pytest.approx(170.5)),
        (1, pytest.approx(180.5)),
        (2, pytest.approx(190.5)),
        (3, pytest.approx(200.5)),
    ]
    # Negative integer epochs before t0 also work properly.
    early = compute_predicted_transits(149.0, 171.0, epoch_bkjd=170.5, period_days=10.0)
    assert [n for n, _ in early] == [-2, -1, 0]
    # Invalid period returns empty list.
    assert compute_predicted_transits(100.0, 200.0, epoch_bkjd=120.0, period_days=0.0) == []


def test_bkjd_time_system_consistency() -> None:
    cfg = json.loads((PROCESSED_DIR / "preprocessing_config.json").read_text(encoding="utf-8"))
    assert "bkjd" in cfg["time_system"].lower()

    for split in SPLITS:
        _, _, meta = _load_split(split)
        # Kepler mission spanned ~BKJD 120 to ~1591 (never JD ~2,455,000!).
        assert (meta["transit_midpoint_bkjd"] > 100.0).all()
        assert (meta["transit_midpoint_bkjd"] < 1700.0).all()
        assert (meta["koi_time0bk"] > 100.0).all()
        assert (meta["koi_time0bk"] < 1700.0).all()
        # Check exact ephemeris consistency: midpoint = t0 + n * P
        recomputed = meta["koi_time0bk"] + meta["epoch_index"] * meta["koi_period_days"]
        assert np.allclose(meta["transit_midpoint_bkjd"], recomputed, atol=1e-4)


def test_cleaning_preserves_multi_cadence_transit_dip() -> None:
    # Synthetic unit test of cleaning logic only (not NASA data):
    # Ensure a real 5-cadence negative transit dip is NOT deleted while a positive
    # cosmic-ray spike IS deleted.
    rng = np.random.default_rng(7)
    t = np.arange(0, 2.0, 0.02, dtype=np.float64)
    f = 1000.0 + rng.normal(0.0, 0.8, size=len(t))
    e = np.full_like(t, 0.8)
    q = np.zeros(len(t), dtype=np.int32)
    quarter = np.ones(len(t), dtype=np.int16)

    # Inject a 5-cadence transit dip (-15 sigma) and 1 positive cosmic-ray spike (+15 sigma).
    transit_idx = [40, 41, 42, 43, 44]
    f[transit_idx] = 985.0
    f[70] = 1015.0

    cleaned, counts = clean_lightcurve(t, f, e, q, quarter, DEFAULT_CONFIG)
    assert counts["removed_positive_outliers"] == 1
    assert counts["removed_isolated_negative_glitches"] == 0
    for idx in transit_idx:
        assert np.any(np.isclose(cleaned["time_bkjd"], t[idx]))
    assert not np.any(np.isclose(cleaned["time_bkjd"], t[70]))


def test_window_half_width_caps_short_periods() -> None:
    hw = compute_window_half_width(period_days=0.6, duration_hours=1.5, cfg=DEFAULT_CONFIG)
    assert hw is not None
    assert hw <= 0.48 * 0.6 + 1e-12
    # Rejects impossible geometry where transit fills almost the entire orbit.
    assert compute_window_half_width(period_days=0.5, duration_hours=5.0, cfg=DEFAULT_CONFIG) is None
