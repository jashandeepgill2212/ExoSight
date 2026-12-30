"""Regression tests for Phase S1R.4.2 HTTP security headers middleware (F3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import create_app  # noqa: E402
from backend.app.middleware import REPORT_HTML_CSP  # noqa: E402

PROCESSED_VAL_X = PROJECT_ROOT / "data" / "processed" / "X_val.npy"


def _assert_base_security_headers(headers) -> None:  # type: ignore[no-untyped-def]
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert headers.get("x-frame-options") == "DENY"
    assert headers.get("permissions-policy") == "camera=(), microphone=(), geolocation=()"


@pytest.fixture()
def client() -> TestClient:
    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def sample_window() -> list[list[float]]:
    return np.load(PROCESSED_VAL_X)[0].tolist()


def test_health_returns_security_headers_and_no_store(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model_loaded"] is True
    _assert_base_security_headers(resp.headers)
    assert resp.headers.get("cache-control") == "no-store"
    assert "content-security-policy" not in resp.headers


def test_predict_returns_security_headers_and_no_store(
    client: TestClient, sample_window: list[list[float]]
) -> None:
    resp = client.post("/predict", json={"window": sample_window})
    assert resp.status_code == 200
    assert resp.json()["batch_size"] == 1
    _assert_base_security_headers(resp.headers)
    assert resp.headers.get("cache-control") == "no-store"


def test_v2_routes_remain_functional_with_security_headers(
    client: TestClient, sample_window: list[list[float]]
) -> None:
    for path in (
        "/model/info",
        "/api/v2/explorer?page=1&page_size=5",
        "/api/v2/comparison",
        "/api/v2/data-quality",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, path
        _assert_base_security_headers(resp.headers)
        assert "cache-control" not in resp.headers

    r_exp = client.post(
        "/api/v2/explain",
        json={"window": sample_window, "model_group": "default_policyB", "seed": 42, "ig_steps": 16},
    )
    assert r_exp.status_code == 200
    _assert_base_security_headers(r_exp.headers)
    assert r_exp.headers.get("cache-control") == "no-store"

    r_unc = client.post(
        "/api/v2/uncertainty",
        json={"window": sample_window, "ensemble_group": "default_policyB"},
    )
    assert r_unc.status_code == 200
    _assert_base_security_headers(r_unc.headers)
    assert r_unc.headers.get("cache-control") == "no-store"

    r_unc_list = client.get("/api/v2/uncertainty/samples?ensemble_group=default_policyB&limit=2")
    assert r_unc_list.status_code == 200
    _assert_base_security_headers(r_unc_list.headers)
    assert r_unc_list.headers.get("cache-control") == "no-store"


def test_scientific_html_report_renders_with_scoped_csp(client: TestClient) -> None:
    resp = client.get(
        "/api/v2/reports/scientific/html?include_xai_example=false&include_uncertainty_example=false"
    )
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    _assert_base_security_headers(resp.headers)
    assert resp.headers.get("content-security-policy") == REPORT_HTML_CSP
    assert resp.headers.get("x-content-type-options") == "nosniff"
    body = resp.text
    assert "<!DOCTYPE html>" in body
    assert "<style>" in body
    assert 'onclick="window.print()"' in body
    assert "<svg " in body


def test_docs_and_redoc_remain_accessible_without_blocking_csp(client: TestClient) -> None:
    for path in ("/docs", "/redoc"):
        resp = client.get(path)
        assert resp.status_code == 200
        _assert_base_security_headers(resp.headers)
        assert "content-security-policy" not in resp.headers
        assert "cache-control" not in resp.headers


def test_cors_preflight_allowed_and_untrusted_origins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://exosight.vercel.app,http://127.0.0.1:3000")
    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    with TestClient(app) as tc:
        allowed = tc.options(
            "/predict",
            headers={
                "Origin": "https://exosight.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "https://exosight.vercel.app"
        assert allowed.headers.get("access-control-allow-credentials") is None
        _assert_base_security_headers(allowed.headers)

        untrusted = tc.options(
            "/predict",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in untrusted.headers
        _assert_base_security_headers(untrusted.headers)


def test_error_responses_include_security_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.routes import prediction as pred_route

    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    with TestClient(app, raise_server_exceptions=False) as tc:
        r_400 = tc.post("/predict", json={})
        assert r_400.status_code == 400
        _assert_base_security_headers(r_400.headers)
        assert r_400.headers.get("cache-control") == "no-store"

        r_404 = tc.get("/does-not-exist")
        assert r_404.status_code == 404
        _assert_base_security_headers(r_404.headers)

        r_422 = tc.post("/predict", content="{bad", headers={"Content-Type": "application/json"})
        assert r_422.status_code == 422
        _assert_base_security_headers(r_422.headers)
        assert r_422.headers.get("cache-control") == "no-store"

        r_503 = tc.get("/api/v2/transit-lab/targets")
        assert r_503.status_code == 503
        _assert_base_security_headers(r_503.headers)

        def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("boom internal detail")

        monkeypatch.setattr(pred_route, "run_prediction", boom)
        r_500 = tc.post("/predict", json={"window": [[0.0] * 101, [0.0] * 101]})
        assert r_500.status_code == 500
        assert r_500.json() == {"detail": "Internal server error."}
        _assert_base_security_headers(r_500.headers)
        assert r_500.headers.get("cache-control") == "no-store"
