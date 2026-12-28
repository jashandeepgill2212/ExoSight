"""Isolated Stage B2 tests: manifests, v2.0.1 ledger enums, split inheritance, & hashes."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.acquire_trackb_lightcurves_v2 import (  # noqa: E402
    EXPECTED_B1_HASHES,
    EXPECTED_CATALOG_SHA256,
    SPECIAL_CAP_OVERRIDE_KEPIDS,
    _clarified_regime,
    _kepid_prefix,
)

CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
TRACKA_PROV = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
TRACKA_SPLIT = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
TRACKB_META = PROJECT_ROOT / "data" / "metadata_v2" / "trackB"
B2_LEDGER = TRACKB_META / "trackB_selection_ledger_b2.csv"
TB_RAW = PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackB"
VERIFY_REPORT = TB_RAW / "reports" / "acquisition_verification_trackB_v2.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def test_helper_prefix_and_clarified_regime() -> None:
    assert _kepid_prefix(3233043) == ("0032", "003233043")
    for k in SPECIAL_CAP_OVERRIDE_KEPIDS:
        assert _clarified_regime(k, "other") == "period_cap_overrides_floor"
    assert _clarified_regime(1234567, "uncapped_4x_tdur") == "uncapped_4x_tdur"


def test_b2_ledger_schema_enums_and_class_balance() -> None:
    led = pd.read_csv(B2_LEDGER)
    assert set(led["queue_role"].unique()).issubset({"primary", "backup", "backup_replacement", "unused_backup"})
    assert set(led["final_inclusion_status"].unique()).issubset(
        {"pending_acquisition", "unused_backup", "included", "excluded_failed", "unused"}
    )

    inc = led.loc[led["final_inclusion_status"] == "included"]
    assert len(inc) == 300
    assert inc["kepid"].nunique() == 300
    assert int((inc["koi_disposition"] == "CONFIRMED").sum()) == 150
    assert int((inc["koi_disposition"] == "FALSE POSITIVE").sum()) == 150

    # Every backup_replacement must link to original_kepid and replaced_kepid
    repl = led.loc[led["queue_role"] == "backup_replacement"]
    for _, r in repl.iterrows():
        assert pd.notna(r["replaced_kepid"]) and str(r["replaced_kepid"]).strip() != ""
        assert int(r["original_kepid"]) != int(r["kepid"])

    # Every excluded_failed must carry non-empty failure_stage and failure_reason
    failed = led.loc[led["final_inclusion_status"] == "excluded_failed"]
    for _, r in failed.iterrows():
        assert str(r["failure_stage"]).strip() not in ("", "none")
        assert str(r["failure_reason"]).strip() != ""


def test_split_inheritance_and_tracka_disjointness() -> None:
    led = pd.read_csv(B2_LEDGER)
    inc = led.loc[led["final_inclusion_status"] == "included"]
    tb_sp = json.loads((TRACKB_META / "trackB_split_reference_v2.json").read_text(encoding="utf-8"))
    orig_map = {int(k): "train" for k in tb_sp["train_kepids"]}
    orig_map.update({int(k): "val" for k in tb_sp["val_kepids"]})
    orig_map.update({int(k): "test" for k in tb_sp["test_kepids"]})

    for _, r in inc.iterrows():
        assert orig_map[int(r["original_kepid"])] == str(r["inherited_split"])

    assert int((inc["inherited_split"] == "train").sum()) == 210
    assert int((inc["inherited_split"] == "val").sum()) == 45
    assert int((inc["inherited_split"] == "test").sum()) == 45

    ta = json.loads(TRACKA_SPLIT.read_text(encoding="utf-8"))
    ta_ids = set(ta["train_kepids"]) | set(ta["val_kepids"]) | set(ta["test_kepids"]) | {int(e["kepid"]) for e in ta["excluded"]}
    assert set(inc["kepid"].astype(int)).isdisjoint(ta_ids)


def test_independent_verification_report_passed() -> None:
    rep = json.loads(VERIFY_REPORT.read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["targets_verified"] == 300
    assert rep["rows_exact_conservation"] is True
    assert rep["issue_count"] == 0
    assert rep["b1_hash_mismatches"] == []
    assert rep["protected_v1_mismatches"] == []


def test_catalogue_b1_and_v1_hashes_unchanged() -> None:
    assert _sha(CATALOG_PATH) == EXPECTED_CATALOG_SHA256
    for fn, exp in EXPECTED_B1_HASHES.items():
        assert _sha(TRACKB_META / fn) == exp, f"B1 file altered: {fn}"
    prov = json.loads(TRACKA_PROV.read_text(encoding="utf-8"))
    for rel, exp in prov["v1_reference_hashes_sha256"].items():
        assert _sha(PROJECT_ROOT / rel) == exp, f"v1 file altered: {rel}"
