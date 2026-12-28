"""Isolated Stage B3 tests for Track B preprocessing (conservation, policies, splits, determinism)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import DEFAULT_CONFIG  # noqa: E402
from ml.training.preprocess_lightcurves_v2 import (  # noqa: E402
    DEFAULT_BITMASK,
    HARD_BITMASK,
    REMOVAL_KEYS,
    _load_sibling_map,
    analyze_sibling_contamination,
    clean_lightcurve_v2,
)
from ml.training.preprocess_trackb_v2 import (  # noqa: E402
    B1_SPLIT_PATH,
    B2_LEDGER_PATH,
    CATALOG_PATH,
    DEFAULT_OUTPUT_ROOT,
    EXPECTED_B1_HASHES,
    EXPECTED_CATALOG_SHA256,
    TRACKA_PROV_PATH,
    TRACKB_META_DIR,
    TRACKB_RUNS,
    run_one_trackb_config,
)

TRACKA_SPLIT_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def test_b3_outputs_conservation_shapes_and_finiteness() -> None:
    for run_name, _, _ in TRACKB_RUNS:
        run_dir = DEFAULT_OUTPUT_ROOT / run_name
        rep = json.loads((run_dir / "preprocessing_report_v2.json").read_text(encoding="utf-8"))
        assert rep["conservation_exact_passed"] is True
        c = rep["conservation_totals"]
        assert c["raw_cadences"] == 19477012
        assert c["raw_cadences"] - sum(c[k] for k in REMOVAL_KEYS) == c["clean_cadences"]
        assert rep["cross_target_duplicate_tensor_hashes"] == 0

        for trow in rep["target_summary"]:
            tc = trow["conservation"]
            assert tc["raw_cadences"] - sum(tc[k] for k in REMOVAL_KEYS) == tc["clean_cadences"]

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

        for fn, exp_sha in rep["output_hashes_sha256"].items():
            assert _sha(run_dir / fn) == exp_sha


def test_b3_overlap_identities_and_quality_behavior() -> None:
    rep_a = json.loads((DEFAULT_OUTPUT_ROOT / "default_policyA" / "preprocessing_report_v2.json").read_text(encoding="utf-8"))
    rep_h = json.loads((DEFAULT_OUTPUT_ROOT / "hard_policyB" / "preprocessing_report_v2.json").read_text(encoding="utf-8"))
    for key in ("overlap_nonfinite_time_vs_default_bitmask", "overlap_nonfinite_time_vs_hard_bitmask"):
        ov = rep_a["diagnostics"][key]
        assert ov["union_nonfinite_time_or_bitmask"] == (
            ov["nonfinite_time_count"] + ov["bitmask_flagged_raw_count"] - ov["intersection_nonfinite_time_and_bitmask"]
        )
        assert ov["union_nonfinite_time_or_bitmask"] == (
            ov["nonfinite_time_only"] + ov["bitmask_flagged_finite_time_only"] + ov["intersection_nonfinite_time_and_bitmask"]
        )
    # HARD_BITMASK must remove strictly more quality-flagged cadences than DEFAULT_BITMASK.
    assert rep_h["conservation_totals"]["removed_quality_flag"] > rep_a["conservation_totals"]["removed_quality_flag"]
    assert rep_h["windows_with_core_nonzero_quality"] < rep_a["windows_with_core_nonzero_quality"]


def test_b3_sibling_policies_and_target_core_protection() -> None:
    for run_name in ("default_policyA", "default_policyB", "hard_policyB"):
        m = pd.concat(
            [pd.read_csv(DEFAULT_OUTPUT_ROOT / run_name / f"{sp}_metadata.csv") for sp in ("train", "val", "test")],
            ignore_index=True,
        )
        if run_name == "default_policyA":
            assert int((m["sibling_oot_cadences_excluded_from_baseline"] > 0).sum()) == 0
        else:
            assert int(m["sibling_core_overlap"].sum()) == 0

    # Synthetic invariant: target transit core is NEVER masked even when sibling coincides.
    t_win = np.linspace(99.2, 100.8, 81)
    sibs = [{"kepoi_name": "K00001.02", "koi_disposition": "CANDIDATE", "koi_period": 10.0, "koi_time0bk": 100.0, "koi_duration": 4.8}]
    smeta, smask = analyze_sibling_contamination(t_win, 100.0, 0.2, 0.8, "K00001.01", "CONFIRMED", sibs)
    assert smeta["sibling_core_overlap"] is True
    assert not np.any(smask & (np.abs(t_win - 100.0) <= 0.1))


def test_b3_frozen_split_inheritance_and_zero_leakage() -> None:
    sp_ref = json.loads(B1_SPLIT_PATH.read_text(encoding="utf-8"))
    r_tr, r_va, r_te = set(sp_ref["train_kepids"]), set(sp_ref["val_kepids"]), set(sp_ref["test_kepids"])
    ta = json.loads(TRACKA_SPLIT_PATH.read_text(encoding="utf-8"))
    ta_ids = set(ta["train_kepids"]) | set(ta["val_kepids"]) | set(ta["test_kepids"]) | {int(e["kepid"]) for e in ta["excluded"]}

    for run_name, _, _ in TRACKB_RUNS:
        run_dir = DEFAULT_OUTPUT_ROOT / run_name
        tr = set(pd.read_csv(run_dir / "train_metadata.csv")["kepid"].astype(int))
        va = set(pd.read_csv(run_dir / "val_metadata.csv")["kepid"].astype(int))
        te = set(pd.read_csv(run_dir / "test_metadata.csv")["kepid"].astype(int))
        assert tr.issubset(r_tr) and va.issubset(r_va) and te.issubset(r_te)
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
        assert (tr | va | te).isdisjoint(ta_ids)


def test_b3_deterministic_repeat_run_subset(tmp_path: Path) -> None:
    sp_ref = json.loads(B1_SPLIT_PATH.read_text(encoding="utf-8"))
    sp_map = {int(k): "train" for k in sp_ref["train_kepids"]}
    sp_map.update({int(k): "val" for k in sp_ref["val_kepids"]})
    sp_map.update({int(k): "test" for k in sp_ref["test_kepids"]})

    led = pd.read_csv(B2_LEDGER_PATH)
    inc = led.loc[led["final_inclusion_status"] == "included"].sort_values("kepid")
    # Pick 2 stars per split (1 C + 1 FP each = 6 stars total) for fast authentic determinism test.
    subset_rows = []
    for sp_name in ("train", "val", "test"):
        sp_df = inc.loc[inc["inherited_split"] == sp_name]
        subset_rows.append(sp_df.loc[sp_df["koi_disposition"] == "CONFIRMED"].iloc[0])
        subset_rows.append(sp_df.loc[sp_df["koi_disposition"] == "FALSE POSITIVE"].iloc[0])
    sub_df = pd.DataFrame(subset_rows)
    sib_map = _load_sibling_map(CATALOG_PATH)

    r1 = run_one_trackb_config("default_policyB", "default", "policyB", sub_df, sp_map, sib_map, {}, tmp_path / "run1")
    r2 = run_one_trackb_config("default_policyB", "default", "policyB", sub_df, sp_map, sib_map, {}, tmp_path / "run2")
    assert r1["output_hashes_sha256"] == r2["output_hashes_sha256"]


def test_b3_protected_hashes_unchanged() -> None:
    assert _sha(CATALOG_PATH) == EXPECTED_CATALOG_SHA256
    for fn, exp in EXPECTED_B1_HASHES.items():
        assert _sha(TRACKB_META_DIR / fn) == exp
    prov = json.loads(TRACKA_PROV_PATH.read_text(encoding="utf-8"))
    for rel, exp in prov["v1_reference_hashes_sha256"].items():
        assert _sha(PROJECT_ROOT / rel) == exp
