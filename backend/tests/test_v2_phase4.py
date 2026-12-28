"""Tests for ExoSight V2 Phase 4: Scientific Report Generator & System Hardening."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.catalog_service_v2 import CatalogServiceV2
from backend.app.services.comparison_service_v2 import ComparisonServiceV2
from backend.app.services.quality_monitor_v2 import QualityMonitorServiceV2
from backend.app.services.report_service_v2 import MANDATORY_DISCLOSURES, ReportServiceV2
from backend.app.services.uncertainty_service_v2 import UncertaintyServiceV2
from backend.app.services.xai_service_v2 import XAIServiceV2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _client() -> TestClient:
    return TestClient(create_app())


def test_scientific_report_json_dynamic_metrics_and_disclosures() -> None:
    tb_five = json.loads(
        (PROJECT_ROOT / "data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json").read_text(encoding="utf-8")
    )
    src_polb_auc = next(g for g in tb_five["groups"] if g["group"] == "primary_cnn|default_policyB")["target_mean"]["roc_auc"]["mean"]

    with _client() as client:
        r = client.get("/api/v2/reports/scientific")
        assert r.status_code == 200
        body = r.json()
        assert body["warnings"] == []
        assert len(body["mandatory_disclosures"]) == len(MANDATORY_DISCLOSURES)
        assert body["sections"]["comparison"]["track_a"]["test_independent_stars"] == 15
        assert body["sections"]["comparison"]["track_b"]["test_independent_stars"] == 45
        api_polb_auc = next(
            g for g in body["sections"]["comparison"]["track_b"]["groups"] if g["group"] == "primary_cnn|default_policyB"
        )["test_target_mean"]["roc_auc"]["mean"]
        assert api_polb_auc == src_polb_auc
        assert body["sections"]["xai_example"] is not None
        assert body["sections"]["uncertainty_example"] is not None
        assert "C:\\PROJECTS" not in json.dumps(body)


def test_scientific_report_html_print_ready_and_escaped() -> None:
    with _client() as client:
        r = client.get("/api/v2/reports/scientific/html")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert r.headers.get("x-content-type-options") == "nosniff"
        doc = r.text
        assert "<!DOCTYPE html>" in doc
        assert "@page" in doc and "@media print" in doc
        assert "<svg " in doc
        assert "unverified_cumulative_vs_dr25" in doc
        assert "45 independent Track B stars" in doc
        assert "15 independent Track A stars" in doc
        assert "cross-quarter" in doc.lower() or "quarter-to-quarter" in doc.lower()
        assert "does not establish physical transit causality" in doc
        assert "C:\\PROJECTS" not in doc

        # Query validation
        assert client.get("/api/v2/reports/scientific?sample_index=99999").status_code == 422


def test_report_missing_or_corrupt_artifacts_warn_honestly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{corrupt", encoding="utf-8")

    with _client() as client:
        bad_cat = CatalogServiceV2(catalog_path=missing)
        bad_cat.load()
        client.app.state.report_service_v2 = ReportServiceV2(
            catalog_service=bad_cat,
            comparison_service=ComparisonServiceV2(tracka_master_path=bad_json),
            quality_service=QualityMonitorServiceV2(tracka_ver_path=missing),
            xai_service=XAIServiceV2(ckpt_dir=tmp_path),
            uncertainty_service=UncertaintyServiceV2(ckpt_dir=tmp_path),
            model_config_path=missing,
        )
        r = client.get("/api/v2/reports/scientific")
        assert r.status_code == 200
        body = r.json()
        assert len(body["warnings"]) >= 4
        assert body["sections"]["catalogue"] is None
        assert body["sections"]["comparison"] is None
        assert body["sections"]["quality"] is None
        assert body["sections"]["model_config"] is None

        rh = client.get("/api/v2/reports/scientific/html")
        assert rh.status_code == 200
        assert "Availability Warnings" in rh.text
        assert "unavailable" in rh.text.lower()


def test_openapi_cleanup_and_v1_contract_preserved() -> None:
    with _client() as client:
        oa = client.get("/openapi.json")
        assert oa.status_code == 200
        spec = oa.json()
        assert "b.tech" not in spec["info"]["description"].lower()
        for path in ("/health", "/model/info", "/predict"):
            assert path in spec["paths"]
        assert client.get("/health").status_code == 200
        assert client.get("/health").json()["model_loaded"] is True
