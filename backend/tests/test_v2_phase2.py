"""Tests for ExoSight V2 Phase 2: Transit Analysis Lab & False-Positive Diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.fp_diagnostics_v2 import (
    STATUS_AVAILABLE,
    STATUS_INSUFFICIENT,
    STATUS_NOT_COMPUTABLE,
    compute_ingress_egress_diagnostic,
    compute_odd_even_diagnostic,
    compute_secondary_eclipse_diagnostic,
    compute_vu_morphology_diagnostic,
)
from backend.app.services.lightcurve_service_v2 import (
    BKJD_OFFSET,
    LightCurveServiceV2,
    _BoundedTargetCache,
    bjd_to_bkjd,
    bkjd_to_bjd,
    compute_folded_phase_days,
    detect_time_gaps,
    downsample_envelope,
)


def _client() -> TestClient:
    return TestClient(create_app())


def test_bkjd_conversion_and_phase_folding() -> None:
    assert bkjd_to_bjd(135.0) == 135.0 + BKJD_OFFSET
    assert abs(bjd_to_bkjd(bkjd_to_bjd(500.25)) - 500.25) < 1e-9
    t = np.array([100.0, 102.5, 105.0, 110.0, 114.9])
    ph = compute_folded_phase_days(t, epoch_bkjd=100.0, period_days=5.0)
    assert np.all(ph >= -2.5) and np.all(ph < 2.5)
    assert abs(ph[0]) < 1e-9
    assert abs(ph[2]) < 1e-9
    assert abs(ph[4] - (-0.1)) < 1e-9


def test_gaps_and_envelope_downsampling_preserve_dips_and_endpoints() -> None:
    t = np.linspace(0.0, 10.0, 500)
    t_with_gap = np.concatenate([t[:200], t[230:]])
    gaps = detect_time_gaps(t_with_gap, gap_threshold_days=0.25)
    assert len(gaps) == 1
    assert gaps[0]["duration_days"] > 0.5

    y = np.zeros_like(t)
    y[250] = -0.05  # sharp synthetic transit dip
    dx, dy, _, was_ds = downsample_envelope(t, y, max_points=60)
    assert was_ds is True
    assert dx[0] == t[0] and dx[-1] == t[-1]
    assert np.isclose(np.min(dy), -0.05)


def test_lru_cache_strict_bounds_and_eviction() -> None:
    c_lo = _BoundedTargetCache(max_size=2)
    assert c_lo.max_size == 8  # clamped to min 8
    c_hi = _BoundedTargetCache(max_size=99)
    assert c_hi.max_size == 16  # clamped to max 16

    for i in range(10):
        c_lo.put(("trackB", i), {"idx": i})
    st = c_lo.stats()
    assert st["current_size"] == 8
    assert st["evictions"] == 2
    assert c_lo.get(("trackB", 0)) is None  # evicted LRU
    assert c_lo.get(("trackB", 9)) is not None  # hit


def test_synthetic_diagnostic_units_and_insufficient_states() -> None:
    # Synthetic unit test only — never used in dashboard results.
    t = np.arange(0.0, 200.0, 0.02)
    p, t0, dur = 5.0, 2.0, 0.20
    ph = compute_folded_phase_days(t, t0, p)
    ep_n = np.rint((t - t0) / p).astype(np.int64)
    rel = np.zeros_like(t)
    in_tr = np.abs(ph) <= 0.5 * dur
    rel[in_tr & (ep_n % 2 == 0)] = -0.002  # 2000 ppm even
    rel[in_tr & (ep_n % 2 != 0)] = -0.001  # 1000 ppm odd
    sec_m = np.abs((((t - t0) / p) % 1.0) - 0.5) <= 0.02
    rel[sec_m] = -0.0005  # 500 ppm secondary dip

    oe = compute_odd_even_diagnostic(t, rel, t0, p, dur)
    assert oe["status"] == STATUS_AVAILABLE
    assert abs(oe["value"]["even_depth_ppm"] - 2000.0) < 5.0
    assert abs(oe["value"]["odd_depth_ppm"] - 1000.0) < 5.0

    sec = compute_secondary_eclipse_diagnostic(t, rel, t0, p, dur)
    assert sec["status"] == STATUS_AVAILABLE
    assert sec["value"]["phase_05_dip_ppm"] > 0

    sec_short = compute_secondary_eclipse_diagnostic(t, rel, t0, 0.3, 0.2)
    assert sec_short["status"] == STATUS_NOT_COMPUTABLE

    vu = compute_vu_morphology_diagnostic(t, rel, t0, p, dur)
    assert vu["status"] == STATUS_AVAILABLE

    # Sparse limb sampling triggers honest Insufficient Data.
    t_sparse = np.array([1.95, 2.0, 2.05, 6.95, 7.0, 7.05])
    r_sparse = np.array([-0.001, -0.002, -0.001, -0.001, -0.002, -0.001])
    ie_sparse = compute_ingress_egress_diagnostic(t_sparse, r_sparse, t0, p, dur)
    assert ie_sparse["status"] == STATUS_INSUFFICIENT
    oe_sparse = compute_odd_even_diagnostic(t_sparse, r_sparse, t0, p, dur)
    assert oe_sparse["status"] == STATUS_INSUFFICIENT


def test_real_transit_lab_and_diagnostics_endpoints() -> None:
    with _client() as client:
        rt = client.get("/api/v2/transit-lab/targets?limit=400")
        assert rt.status_code == 200
        assert rt.json()["total_available_targets"] == 400

        # Track B confirmed target (K00355.01)
        rlc = client.get("/api/v2/transit-lab/K00355.01/lightcurve?track=trackB&policy=default_policyB&max_points=800")
        assert rlc.status_code == 200
        body = rlc.json()
        assert body["time_convention"]["system"] == "BKJD"
        assert body["time_convention"]["bjd_offset"] == 2454833.0
        assert len(body["representations"]["raw_observed_flux"]["points"]) <= 800
        assert body["representations"]["transit_centered"]["available"] is True
        assert body["representations"]["transit_centered"]["model_input_window"]["shape"] == [2, 101]
        assert "C:\\PROJECTS" not in json.dumps(body)

        # Track B rejected zero-window target (KIC 7117003 / K03514.01)
        r711 = client.get("/api/v2/transit-lab/K03514.01/lightcurve?track=trackB&policy=default_policyB")
        assert r711.status_code == 200
        assert r711.json()["representations"]["transit_centered"]["available"] is False

        # Track B multi-KOI target (KIC 4150611 / K03156.01) diagnostics + Track A target
        rd = client.get("/api/v2/diagnostics/K03156.01?track=trackB&policy=default_policyB")
        assert rd.status_code == 200
        dbody = rd.json()
        assert "not confirmed false-positive" in dbody["headline_classification_notice"].lower()
        sib_ind = next(x for x in dbody["indicators"] if x["id"] == "sibling_koi_overlap")
        assert sib_ind["status"] == STATUS_AVAILABLE
        assert sib_ind["value"]["other_sibling_kois_on_star"] >= 1
        assert len(dbody["unavailable_external_diagnostics"]) == 4
        assert "C:\\PROJECTS" not in json.dumps(dbody)

        # Track A target with hard_policyB
        rd_a = client.get("/api/v2/diagnostics/K01586.01?track=trackA&policy=hard_policyB")
        assert rd_a.status_code == 200
        q_ind = next(x for x in rd_a.json()["indicators"] if x["id"] == "quality_flag_density")
        assert q_ind["value"]["bitmask_value"] == 1664431

        # Error validation
        assert client.get("/api/v2/transit-lab/NO_SUCH_KOI/lightcurve").status_code == 404
        assert client.get("/api/v2/transit-lab/K00355.01/lightcurve?track=trackB&policy=default_policyC").status_code == 400
        assert client.get("/api/v2/transit-lab/K00355.01/lightcurve?max_points=99999").status_code == 422
        assert client.get("/api/v2/diagnostics/NO_SUCH_KOI").status_code == 404
        assert client.get("/api/v2/diagnostics/K00355.01?track=trackB&policy=invalid").status_code == 400


def test_corrupt_or_missing_npz_returns_503_safely(tmp_path: Path) -> None:
    bad_root = tmp_path
    with _client() as client:
        svc = LightCurveServiceV2(project_root=bad_root)
        client.app.state.lightcurve_service_v2 = svc
        # Index uses default manifest path -> real target exists, but NPZ under bad_root is missing -> 503
        r = client.get("/api/v2/transit-lab/K00355.01/lightcurve?track=trackB")
        assert r.status_code == 503
        assert str(tmp_path) not in r.text
