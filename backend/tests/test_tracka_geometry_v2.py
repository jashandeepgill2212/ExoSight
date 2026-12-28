"""Isolated Stage 1 v2 tests: geometry eligibility & Track A provenance/split integrity.

Tests the EXISTING compute_window_half_width() helper directly from
ml.training.preprocess_lightcurves without duplicating any geometry formula
and without modifying any v1 files or tests.
"""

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

from ml.training.preprocess_lightcurves import (  # noqa: E402
    DEFAULT_CONFIG,
    compute_window_half_width,
)

CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
PILOT_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRACKA_META_DIR = PROJECT_ROOT / "data" / "metadata_v2" / "trackA"
PROVENANCE_PATH = TRACKA_META_DIR / "koi_provenance_v2.json"
SPLIT_REF_PATH = TRACKA_META_DIR / "trackA_split_reference_v2.json"


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _load_v1_split_meta(split: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{split}_metadata.csv")


def test_default_config_geometry_parameters() -> None:
    assert DEFAULT_CONFIG["window_half_width_durations"] == 4.0
    assert DEFAULT_CONFIG["min_window_half_width_days"] == 0.20
    assert DEFAULT_CONFIG["max_window_half_width_period_frac"] == 0.48
    assert DEFAULT_CONFIG["min_required_half_width_durations"] == 1.5


def test_all_v1_pilot_targets_match_expected_geometry_eligibility() -> None:
    pilot = pd.read_csv(PILOT_PATH)
    assert len(pilot) == 100

    train_meta = _load_v1_split_meta("train")
    val_meta = _load_v1_split_meta("val")
    test_meta = _load_v1_split_meta("test")
    usable_meta = pd.concat([train_meta, val_meta, test_meta], ignore_index=True)

    # Map usable kepid -> recorded window_half_width_days from Phase 4 output.
    recorded_hw = (
        usable_meta.groupby("kepid")["window_half_width_days"].first().to_dict()
    )

    rejected: list[tuple[int, str]] = []
    accepted: list[int] = []

    for _, row in pilot.iterrows():
        kepid = int(row["kepid"])
        kepoi = str(row["kepoi_name"]).strip()
        hw = compute_window_half_width(
            float(row["koi_period"]),
            float(row["koi_duration"]),
            DEFAULT_CONFIG,
        )
        if hw is None:
            rejected.append((kepid, kepoi))
        else:
            accepted.append(kepid)
            assert kepid in recorded_hw, f"Accepted target {kepid} missing from v1 splits"
            assert hw == pytest.approx(float(recorded_hw[kepid]), abs=1e-5)

    assert len(accepted) == 99
    assert rejected == [(8367298, "K07025.01")]


def test_kic_8367298_rejected_from_catalog_and_pilot() -> None:
    catalog = pd.read_csv(CATALOG_PATH, comment="#", low_memory=False)
    row = catalog.loc[catalog["kepoi_name"].astype(str).str.strip() == "K07025.01"]
    assert len(row) == 1
    rec = row.iloc[0]
    assert int(rec["kepid"]) == 8367298
    assert str(rec["koi_disposition"]).strip() == "FALSE POSITIVE"
    assert (
        compute_window_half_width(
            float(rec["koi_period"]),
            float(rec["koi_duration"]),
            DEFAULT_CONFIG,
        )
        is None
    )


def test_catalog_eligible_binary_geometry_counts() -> None:
    df = pd.read_csv(CATALOG_PATH, comment="#", low_memory=False)
    df["kepid_num"] = pd.to_numeric(df["kepid"], errors="coerce")
    df["kepoi_name"] = df["kepoi_name"].astype(str).str.strip()
    df["koi_disposition"] = df["koi_disposition"].astype(str).str.strip()
    for col in ("koi_period", "koi_time0bk", "koi_duration", "koi_depth"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_mask = (
        df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])
        & df["kepid_num"].notna()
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
    elig = df.loc[valid_mask].copy()
    elig["hw"] = [
        compute_window_half_width(float(p), float(d), DEFAULT_CONFIG)
        for p, d in zip(elig["koi_period"], elig["koi_duration"])
    ]

    conf_bad = elig.loc[(elig["koi_disposition"] == "CONFIRMED") & elig["hw"].isna()]
    fp_bad = elig.loc[(elig["koi_disposition"] == "FALSE POSITIVE") & elig["hw"].isna()]

    assert len(conf_bad) == 0
    assert len(fp_bad) == 110
    assert int(fp_bad["kepid_num"].nunique()) == 110


def test_threshold_boundary_cases() -> None:
    # Under DEFAULT_CONFIG: 0.48 * P >= 1.5 * T_dur  <=>  T_dur / P <= 0.32
    # Use P = 1.0 d so T_dur (days) == T_dur / P, and exact T_dur = 0.32 d (7.68 hr).
    p = 1.0
    hw_below = compute_window_half_width(p, 0.3199 * 24.0, DEFAULT_CONFIG)
    assert hw_below is not None
    assert hw_below == pytest.approx(0.48, rel=1e-12)

    hw_exact = compute_window_half_width(p, 7.68, DEFAULT_CONFIG)
    assert hw_exact is not None
    assert hw_exact == pytest.approx(0.48, rel=1e-12)

    # Strictly beyond 0.32 threshold must be rejected.
    assert compute_window_half_width(p, 0.3201 * 24.0, DEFAULT_CONFIG) is None

    # Floor regime: tiny duration hits min_window_half_width_days (0.20 d).
    hw_floor = compute_window_half_width(10.0, 0.5, DEFAULT_CONFIG)
    assert hw_floor == pytest.approx(0.20, rel=1e-12)

    # Desired 4 * T_dur regime (uncapped): P = 20 d, T_dur = 2.4 hr = 0.1 d -> 0.4 d.
    hw_desired = compute_window_half_width(20.0, 2.4, DEFAULT_CONFIG)
    assert hw_desired == pytest.approx(0.40, rel=1e-12)

    # Period-cap regime (still feasible): P = 0.6 d, T_dur = 2.0 hr (0.0833 d) -> 4*T_dur=0.333 d > cap 0.288 d.
    hw_cap = compute_window_half_width(0.6, 2.0, DEFAULT_CONFIG)
    assert hw_cap == pytest.approx(0.48 * 0.6, rel=1e-12)


def test_config_overrides_respected() -> None:
    # K07025.01: P = 5.1348689 d, dur = 48.69 hr (T_dur/P = 0.3951).
    # Rejected under default max_window_half_width_period_frac=0.48 (cap = 2.465 d < 3.043 d).
    assert compute_window_half_width(5.1348689, 48.69, DEFAULT_CONFIG) is None

    # Raising max_window_half_width_period_frac to 0.60 makes cap = 3.081 d >= 3.043 d.
    cfg_relaxed_cap = dict(DEFAULT_CONFIG)
    cfg_relaxed_cap["max_window_half_width_period_frac"] = 0.60
    hw_relaxed = compute_window_half_width(5.1348689, 48.69, cfg_relaxed_cap)
    assert hw_relaxed is not None
    assert hw_relaxed == pytest.approx(0.60 * 5.1348689, rel=1e-12)

    # Tightening max_window_half_width_period_frac rejects a normally accepted target.
    cfg_tight_cap = dict(DEFAULT_CONFIG)
    cfg_tight_cap["max_window_half_width_period_frac"] = 0.20
    assert compute_window_half_width(1.0, 4.0, cfg_tight_cap) is None  # T_dur/P=0.1667, 0.20<0.25

    # Overriding min_required_half_width_durations changes boundary directly.
    cfg_min_req = dict(DEFAULT_CONFIG)
    cfg_min_req["min_required_half_width_durations"] = 1.0
    hw_min_req = compute_window_half_width(5.1348689, 48.69, cfg_min_req)
    assert hw_min_req is not None
    assert hw_min_req == pytest.approx(0.48 * 5.1348689, rel=1e-12)

    # Overriding window_half_width_durations and min_window_half_width_days.
    cfg_custom = dict(DEFAULT_CONFIG)
    cfg_custom["window_half_width_durations"] = 2.0
    cfg_custom["min_window_half_width_days"] = 0.05
    assert compute_window_half_width(20.0, 2.4, cfg_custom) == pytest.approx(0.20, rel=1e-12)


@pytest.mark.parametrize(
    ("period", "duration"),
    [
        (0.0, 2.0),
        (-5.0, 2.0),
        (10.0, 0.0),
        (10.0, -2.0),
        (0.0, 0.0),
        (math.nan, 2.0),
        (10.0, math.nan),
        (math.inf, 2.0),
        (-math.inf, 2.0),
        (10.0, math.inf),
        (10.0, -math.inf),
        (math.nan, math.nan),
    ],
)
def test_invalid_inputs_return_none_safely(period: float, duration: float) -> None:
    assert compute_window_half_width(period, duration, DEFAULT_CONFIG) is None


def test_tracka_provenance_and_split_reference_integrity() -> None:
    assert PROVENANCE_PATH.is_file()
    assert SPLIT_REF_PATH.is_file()

    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    assert prov["track"] == "Track A"
    assert prov["labels"]["label_column_used"] == "koi_disposition"
    assert prov["labels"]["release_alignment_status"] == "unverified_cumulative_vs_dr25"
    assert prov["labels"]["koi_pdisposition_present"] is False
    assert prov["labels"]["dr25_koi_table_present_locally"] is False
    assert prov["lightcurves"]["fits_data_rel_header"] == 25
    assert prov["geometry_helper"]["function"] == "compute_window_half_width"
    assert prov["catalogue"]["sha256"] == _sha256_upper(CATALOG_PATH)

    # Confirm every recorded v1 reference hash matches disk verbatim.
    for rel_path, expected_hash in prov["v1_reference_hashes_sha256"].items():
        full_path = PROJECT_ROOT / rel_path
        assert full_path.is_file(), f"Missing referenced v1 file: {rel_path}"
        assert _sha256_upper(full_path) == expected_hash, f"Hash mismatch for {rel_path}"

    # Verify exact Track A split reference matches existing v1 split metadata.
    ref = json.loads(SPLIT_REF_PATH.read_text(encoding="utf-8"))
    pilot = pd.read_csv(PILOT_PATH)
    tr = _load_v1_split_meta("train")
    va = _load_v1_split_meta("val")
    te = _load_v1_split_meta("test")

    assert len(pilot) == 100
    assert ref["counts"]["original_pilot_targets"] == 100
    assert ref["counts"]["usable_targets"] == 99
    assert sorted(tr["kepid"].astype(int).unique().tolist()) == ref["train_kepids"]
    assert sorted(va["kepid"].astype(int).unique().tolist()) == ref["val_kepids"]
    assert sorted(te["kepid"].astype(int).unique().tolist()) == ref["test_kepids"]
    assert len(ref["train_kepids"]) == 69
    assert len(ref["val_kepids"]) == 15
    assert len(ref["test_kepids"]) == 15

    tr_s, va_s, te_s = set(ref["train_kepids"]), set(ref["val_kepids"]), set(ref["test_kepids"])
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)
    assert 8367298 not in (tr_s | va_s | te_s)
    assert set(pilot["kepid"].astype(int)) - (tr_s | va_s | te_s) == {8367298}
