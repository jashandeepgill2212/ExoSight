"""Tests for ExoSight V2 Phase 1 read-only endpoints (/api/v2/*)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.catalog_service_v2 import CatalogServiceV2
from backend.app.services.comparison_service_v2 import ComparisonServiceV2
from backend.app.services.quality_monitor_v2 import QualityMonitorServiceV2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _client() -> TestClient:
    return TestClient(create_app())


def test_explorer_total_rows_pagination_and_provenance() -> None:
    with _client() as client:
        r = client.get("/api/v2/explorer?page=1&page_size=25")
        assert r.status_code == 200
        body = r.json()
        assert body["catalogue_summary"]["total_rows"] == 9564
        assert body["catalogue_summary"]["unique_kepids"] == 8214
        assert body["provenance"]["is_live_feed"] is False
        assert body["provenance"]["release_alignment_status"] == "unverified_cumulative_vs_dr25"
        assert len(body["items"]) == 25
        assert body["pagination"]["total_matching"] == 9564
        # Never leak absolute Windows paths.
        assert "C:\\PROJECTS" not in json.dumps(body)


def test_explorer_search_filters_sorting_and_membership() -> None:
    with _client() as client:
        # Search KIC 7117003 (Track B rejected in B3).
        r = client.get("/api/v2/explorer?q=7117003")
        assert r.status_code == 200
        items = r.json()["items"]
        assert len(items) == 1
        assert items[0]["kepoi_name"] == "K03514.01"
        assert items[0]["cohort_track"] == "Track B"
        assert items[0]["acquisition_status"] == "acquired_rejected_b3"
        assert items[0]["split"] == "train"

        # Search KIC 8367298 (Track A geometry excluded).
        r_a = client.get("/api/v2/explorer/K07025.01")
        assert r_a.status_code == 200
        cand_a = r_a.json()["candidate"]
        assert cand_a["cohort_track"] == "Track A"
        assert cand_a["acquisition_status"] == "acquired_excluded_geometry"

        # Disposition + numeric range filters + sort descending.
        r_f = client.get(
            "/api/v2/explorer?disposition=CONFIRMED&period_min=10&period_max=100"
            "&depth_min=100&duration_min=1&sort_by=koi_period&sort_dir=desc&page_size=10"
        )
        assert r_f.status_code == 200
        rows = r_f.json()["items"]
        assert len(rows) > 0
        assert all(x["koi_disposition"] == "CONFIRMED" for x in rows)
        periods = [x["koi_period_days"] for x in rows]
        assert periods == sorted(periods, reverse=True)

        # Missing KOI measurements stay null (never fabricated).
        r_m = client.get("/api/v2/explorer?sort_by=koi_depth&sort_dir=desc&page=999&page_size=10")
        assert r_m.status_code == 200

        # Invalid filters return 400.
        assert client.get("/api/v2/explorer?disposition=INVALID").status_code == 400
        assert client.get("/api/v2/explorer?sort_by=nonexistent").status_code == 400
        assert client.get("/api/v2/explorer?period_min=100&period_max=10").status_code == 400
        assert client.get("/api/v2/explorer/NONEXISTENT.99").status_code == 404
        assert client.get("/api/v2/explorer/bad!id").status_code == 400


def test_explorer_missing_values_are_null_not_fabricated() -> None:
    with _client() as client:
        r = client.get("/api/v2/explorer?disposition=FALSE%20POSITIVE&page_size=100")
        assert r.status_code == 200
        missing_counts = r.json()["catalogue_summary"]["missing_value_counts"]
        assert missing_counts["koi_depth"] > 0
        svc: CatalogServiceV2 = client.app.state.catalog_service_v2
        # Verify at least one row with missing depth returns None.
        df = svc._ensure_loaded()
        null_koi = str(df.loc[df["koi_depth"].isna(), "kepoi_name"].iloc[0])
        detail = client.get(f"/api/v2/explorer/{null_koi}")
        assert detail.status_code == 200
        assert detail.json()["candidate"]["koi_depth_ppm"] is None


def test_comparison_matches_source_json_and_separates_tracks_and_levels() -> None:
    tb_five = json.loads(
        (PROJECT_ROOT / "data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json").read_text(encoding="utf-8")
    )
    ta_master = json.loads(
        (PROJECT_ROOT / "data/evaluation_v2/trackA/stage4/metrics/stage4_master_metrics.json").read_text(encoding="utf-8")
    )
    with _client() as client:
        r = client.get("/api/v2/comparison")
        assert r.status_code == 200
        body = r.json()
        assert body["track_a"]["test_independent_stars"] == 15
        assert body["track_b"]["test_independent_stars"] == 45
        assert body["track_b"]["b2_acquired_targets"] == 300
        assert body["track_b"]["b3_usable_targets"] == 299
        assert "C:\\PROJECTS" not in json.dumps(body)

        # Verify exact metric parity with Track B five_seed_summary.json.
        api_polb_cnn = next(g for g in body["track_b"]["groups"] if g["group"] == "primary_cnn|default_policyB")
        src_polb_cnn = next(g for g in tb_five["groups"] if g["group"] == "primary_cnn|default_policyB")
        assert api_polb_cnn["test_target_mean"]["roc_auc"]["mean"] == src_polb_cnn["target_mean"]["roc_auc"]["mean"]
        assert api_polb_cnn["test_window_correlated"]["roc_auc"]["mean"] == src_polb_cnn["window_correlated"]["roc_auc"]["mean"]
        assert api_polb_cnn["validation"]["target_mean"]["roc_auc"] is not None

        # Verify exact metric parity with Track A stage4_master_metrics.json.
        api_ta_a = next(c for c in body["track_a"]["configurations"] if c["config_name"] == "default_policyA")
        assert (
            api_ta_a["cnn"]["test_target_mean"]["roc_auc"]["mean"]
            == ta_master["primary_summary"]["default_policyA"]["cnn_target_mean_stats"]["roc_auc"]["mean"]
        )


def test_data_quality_conservation_and_attrition() -> None:
    with _client() as client:
        r1 = client.get("/api/v2/data-quality")
        assert r1.status_code == 200
        body = r1.json()
        assert body["verification_scope"] == "lightweight_cached_manifest_check"
        assert body["track_a"]["conservation_default_exact"] is True
        assert body["track_a"]["conservation_hard_exact"] is True
        assert body["track_b"]["conservation_default_exact"] is True
        assert body["track_b"]["conservation_hard_exact"] is True
        assert body["track_b"]["targets_acquired"] == 300
        assert body["track_b"]["targets_usable_after_b3"] == 299
        assert body["track_b"]["multi_koi_fp_by_split"] == {"train": 4, "val": 0, "test": 0}
        assert body["track_b"]["attrition_cases"][0]["kepid"] == 7117003
        assert body["track_b"]["conservation_hard"]["removed_quality_flag"] == 929085
        assert body["track_b"]["conservation_default"]["removed_quality_flag"] == 0
        assert "C:\\PROJECTS" not in json.dumps(body)

        # Second call served from cache.
        r2 = client.get("/api/v2/data-quality")
        assert r2.status_code == 200
        assert r2.json()["served_from_cache"] is True


def test_missing_or_corrupted_v2_artifacts_return_503_safely(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    with _client() as client:
        bad_cat = CatalogServiceV2(catalog_path=missing)
        bad_cat.load()
        client.app.state.catalog_service_v2 = bad_cat
        client.app.state.comparison_service_v2 = ComparisonServiceV2(tracka_master_path=bad_json)
        client.app.state.quality_monitor_service_v2 = QualityMonitorServiceV2(tracka_ver_path=missing)

        assert client.get("/api/v2/explorer").status_code == 503
        assert client.get("/api/v2/explorer/K00752.01").status_code == 503
        assert client.get("/api/v2/comparison").status_code == 503
        assert client.get("/api/v2/data-quality").status_code == 503
        # Existing v1 endpoint remains healthy and unchanged!
        assert client.get("/health").status_code == 200
        assert client.get("/health").json()["model_loaded"] is True
