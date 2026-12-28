"""Isolated Stage B1 tests for Track B offline selector, R1 rule, ledger, split, & determinism."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.training.preprocess_lightcurves import DEFAULT_CONFIG, compute_window_half_width  # noqa: E402
from scripts.select_trackb_targets_v2 import (  # noqa: E402
    EXPECTED_CATALOG_SHA256,
    EXPECTED_CONF_POOL,
    EXPECTED_FP_POOL,
    LEDGER_COLUMNS,
    classify_window_regime,
    run_stage_b1,
    select_representative_koi_r1,
)

TRACKB_DIR = PROJECT_ROOT / "data" / "metadata_v2" / "trackB"
TRACKA_SPLIT_REF = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
TRACKA_PROV = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def test_stage_b1_outputs_exist_and_exact_pools() -> None:
    q = pd.read_csv(TRACKB_DIR / "selection_queue_v2.csv")
    led = pd.read_csv(TRACKB_DIR / "trackB_selection_ledger.csv")
    man = json.loads((TRACKB_DIR / "trackB_selection_manifest_v2.json").read_text(encoding="utf-8"))

    # Exact pools & queue totals
    conf_q = q.loc[q["koi_disposition"] == "CONFIRMED"]
    fp_q = q.loc[q["koi_disposition"] == "FALSE POSITIVE"]
    assert len(conf_q) == EXPECTED_CONF_POOL == 1879
    assert len(fp_q) == EXPECTED_FP_POOL == 4293
    assert len(q) == EXPECTED_CONF_POOL + EXPECTED_FP_POOL == 6172
    assert len(led) == 6172
    assert list(led.columns) == LEDGER_COLUMNS

    # Ranks 1..N contiguous per class
    assert list(conf_q["draw_rank"]) == list(range(1, EXPECTED_CONF_POOL + 1))
    assert list(fp_q["draw_rank"]) == list(range(1, EXPECTED_FP_POOL + 1))

    # Exact 150 + 150 primary selection & complete backups
    prim = q.loc[q["queue_role"] == "primary"]
    assert len(prim) == 300
    assert int((prim["koi_disposition"] == "CONFIRMED").sum()) == 150
    assert int((prim["koi_disposition"] == "FALSE POSITIVE").sum()) == 150
    assert int((q["queue_role"] == "backup").sum()) == 6172 - 300

    # Honest pending/unused B1 ledger semantics
    led_prim = led.loc[led["queue_role"] == "primary"]
    led_bkp = led.loc[led["queue_role"] == "backup"]
    assert (led_prim["download_status"] == "pending").all()
    assert (led_prim["final_inclusion_status"] == "pending_acquisition").all()
    assert led_prim["usable_windows"].isna().all()
    assert led_prim["available_quarters"].isna().all()
    assert (led_bkp["download_status"] == "unused").all()
    assert (led_bkp["final_inclusion_status"] == "unused_backup").all()

    # Manifest output hashes match disk
    for fn, exp_sha in man["output_hashes_sha256"].items():
        assert _sha256_upper(TRACKB_DIR / fn) == exp_sha


def test_no_duplicates_no_tracka_overlap_no_mixed_class_stars() -> None:
    q = pd.read_csv(TRACKB_DIR / "selection_queue_v2.csv")
    assert q["kepid"].nunique() == len(q)
    assert q["representative_kepoi"].nunique() == len(q)

    ta = json.loads(TRACKA_SPLIT_REF.read_text(encoding="utf-8"))
    ta_ids = (
        set(ta["train_kepids"])
        | set(ta["val_kepids"])
        | set(ta["test_kepids"])
        | {int(e["kepid"]) for e in ta["excluded"]}
    )
    assert set(q["kepid"].astype(int)).isdisjoint(ta_ids)

    # Zero mixed CONFIRMED + FALSE POSITIVE stars anywhere in queue
    cat = pd.read_csv(CATALOG_PATH, comment="#", low_memory=False)
    disps = cat.groupby("kepid")["koi_disposition"].apply(lambda s: set(s.astype(str).str.strip())).to_dict()
    for k in q["kepid"].astype(int):
        ds = disps[k]
        assert not ("CONFIRMED" in ds and "FALSE POSITIVE" in ds), f"Mixed star leaked: {k}"


def test_representative_koi_r1_rule_exact() -> None:
    # Unit test of R1 ordering & robust regime classification
    hw_floor = compute_window_half_width(10.0, 0.5, DEFAULT_CONFIG)
    assert hw_floor is not None
    assert classify_window_regime(10.0, 0.5, hw_floor, DEFAULT_CONFIG) == "floor_0.20d"

    hw_cap = compute_window_half_width(0.6, 2.0, DEFAULT_CONFIG)
    assert hw_cap is not None
    assert classify_window_regime(0.6, 2.0, hw_cap, DEFAULT_CONFIG) == "period_cap_0.48P"

    hw_uncap = compute_window_half_width(20.0, 2.4, DEFAULT_CONFIG)
    assert hw_uncap is not None
    assert classify_window_regime(20.0, 2.4, hw_uncap, DEFAULT_CONFIG) == "uncapped_4x_tdur"

    cands = [
        {"kepoi_name": "K00001.01", "window_regime": "period_cap_0.48P"},
        {"kepoi_name": "K00001.03", "window_regime": "uncapped_4x_tdur"},
        {"kepoi_name": "K00001.02", "window_regime": "uncapped_4x_tdur"},
    ]
    assert select_representative_koi_r1(cands)["kepoi_name"] == "K00001.02"

    # Cross-check ALL queue rows against raw catalog using R1 independently
    cat = pd.read_csv(CATALOG_PATH, comment="#", low_memory=False)
    q = pd.read_csv(TRACKB_DIR / "selection_queue_v2.csv")
    cat["kepoi_name"] = cat["kepoi_name"].astype(str).str.strip()
    cat["koi_disposition"] = cat["koi_disposition"].astype(str).str.strip()
    for col in ("koi_period", "koi_time0bk", "koi_duration", "koi_depth"):
        cat[col] = pd.to_numeric(cat[col], errors="coerce")

    multi_q = q.loc[q["n_feasible_same_class_kois"] > 1]
    for _, row in multi_q.iterrows():
        kid = int(row["kepid"])
        cls = str(row["koi_disposition"])
        sub = cat.loc[(cat["kepid"] == kid) & (cat["koi_disposition"] == cls)]
        rec_cands = []
        for _, r in sub.iterrows():
            if not (pd.notna(r["koi_depth"]) and r["koi_depth"] > 0):
                continue
            hw = compute_window_half_width(float(r["koi_period"]), float(r["koi_duration"]), DEFAULT_CONFIG)
            if hw is None:
                continue
            rec_cands.append({
                "kepoi_name": str(r["kepoi_name"]),
                "window_regime": classify_window_regime(float(r["koi_period"]), float(r["koi_duration"]), hw, DEFAULT_CONFIG),
            })
        assert select_representative_koi_r1(rec_cands)["kepoi_name"] == str(row["representative_kepoi"])


def test_split_manifest_totals_classes_and_zero_overlap() -> None:
    sp = json.loads((TRACKB_DIR / "trackB_split_reference_v2.json").read_text(encoding="utf-8"))
    tr = set(sp["train_kepids"])
    va = set(sp["val_kepids"])
    te = set(sp["test_kepids"])
    assert len(tr) == 210 and len(va) == 45 and len(te) == 45
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert sp["summary"]["train"]["confirmed"] == 105
    assert sp["summary"]["train"]["false_positive"] == 105
    assert sp["summary"]["val"]["confirmed"] + sp["summary"]["test"]["confirmed"] == 45
    assert sp["summary"]["val"]["false_positive"] + sp["summary"]["test"]["false_positive"] == 45
    assert sp["summary"]["val"]["confirmed"] in (22, 23)
    assert sp["summary"]["test"]["confirmed"] in (22, 23)

    q = pd.read_csv(TRACKB_DIR / "selection_queue_v2.csv")
    prim_ids = set(q.loc[q["queue_role"] == "primary", "kepid"].astype(int))
    assert (tr | va | te) == prim_ids


def test_cohort_balance_period_bins_and_multiplicity_sum() -> None:
    bal = json.loads((TRACKB_DIR / "trackB_cohort_balance_v2.json").read_text(encoding="utf-8"))
    for cls, expected_pool in (("CONFIRMED", 1879), ("FALSE POSITIVE", 4293)):
        fp = bal["classes"][cls]["full_eligible_pool"]
        sp = bal["classes"][cls]["selected_primary_cohort"]
        assert fp["n_stars"] == expected_pool
        assert sp["n_stars"] == 150
        assert sum(fp["period_bins_days"].values()) == expected_pool
        assert sum(sp["period_bins_days"].values()) == 150
        assert fp["multiplicity"]["single_koi"] + fp["multiplicity"]["multi_koi"] == expected_pool
        assert sp["multiplicity"]["single_koi"] + sp["multiplicity"]["multi_koi"] == 150


def test_deterministic_repeat_run_matches_hashes(tmp_path: Path) -> None:
    run_stage_b1(output_dir=tmp_path)
    for fn in (
        "selection_queue_v2.csv",
        "trackB_selection_ledger.csv",
        "trackB_split_reference_v2.json",
        "trackB_cohort_balance_v2.json",
        "trackB_selection_manifest_v2.json",
    ):
        assert _sha256_upper(tmp_path / fn) == _sha256_upper(TRACKB_DIR / fn), f"Non-deterministic output: {fn}"


def test_source_and_protected_v1_hashes_unchanged() -> None:
    assert _sha256_upper(CATALOG_PATH) == EXPECTED_CATALOG_SHA256
    prov = json.loads(TRACKA_PROV.read_text(encoding="utf-8"))
    for rel, exp in prov["v1_reference_hashes_sha256"].items():
        assert _sha256_upper(PROJECT_ROOT / rel) == exp, f"Protected v1 file changed: {rel}"
