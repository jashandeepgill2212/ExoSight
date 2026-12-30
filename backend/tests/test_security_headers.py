"""Regression tests for Phase S1R.4.2 HTTP security headers middleware (F3)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import create_app  # noqa: E402
from backend.app.middleware import (  # noqa: E402
    APPROVED_PRODUCTION_REPORT_FRAME_ANCESTOR,
    HSTS_HEADER_VALUE,
    REPORT_HTML_CSP,
    REPORT_HTML_PATH,
    SecurityHeadersMiddleware,
    validate_frame_ancestors,
)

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


async def _invoke_security_mw(
    mw: SecurityHeadersMiddleware,
    path: str,
    *,
    scheme: str = "http",
    req_headers: list[tuple[bytes, bytes]] | None = None,
    resp_headers: list[tuple[bytes, bytes]] | None = None,
) -> list[tuple[bytes, bytes]]:
    captured: list[tuple[bytes, bytes]] = []

    async def inner(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": list(resp_headers or [(b"content-type", b"application/json")]),
            }
        )
        await send({"type": "http.response.body", "body": b"{}"})

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg: dict) -> None:
        if msg["type"] == "http.response.start":
            captured.extend(msg["headers"])

    wrapped = SecurityHeadersMiddleware(
        inner,
        trust_proxy_headers=mw.trust_proxy_headers,
        report_frame_ancestors=mw.report_frame_ancestors,
    )
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": scheme,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": list(req_headers or []),
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 80),
    }
    await wrapped(scope, receive, send)
    return captured


def test_hsts_emitted_only_for_trusted_proxy_or_direct_https_without_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Local plain HTTP with TRUST_PROXY_HEADERS unset -> NO HSTS, even with spoofed X-Forwarded-Proto.
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    app_local = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    with TestClient(app_local) as tc:
        r_plain = tc.get("/health")
        assert r_plain.status_code == 200
        assert "strict-transport-security" not in r_plain.headers

        r_spoof = tc.get("/health", headers={"X-Forwarded-Proto": "https"})
        assert r_spoof.status_code == 200
        assert "strict-transport-security" not in r_spoof.headers

    # 2. Trusted proxy (Render production profile) requires verified forwarded HTTPS.
    monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
    app_prod = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    with TestClient(app_prod) as tc:
        # Trusted proxy config ALONE (no X-Forwarded-Proto on plain http) -> NO HSTS.
        r_no_proto = tc.get("/health")
        assert r_no_proto.status_code == 200
        assert "strict-transport-security" not in r_no_proto.headers

        # Trusted proxy + X-Forwarded-Proto: http -> NO HSTS.
        r_http = tc.get("/health", headers={"X-Forwarded-Proto": "http"})
        assert r_http.status_code == 200
        assert "strict-transport-security" not in r_http.headers

        # Trusted proxy + single X-Forwarded-Proto: https -> emits exact host-only HSTS.
        r_https = tc.get("/health", headers={"X-Forwarded-Proto": "https"})
        assert r_https.status_code == 200
        assert r_https.headers.get("strict-transport-security") == HSTS_HEADER_VALUE
        assert "includesubdomains" not in r_https.headers.get("strict-transport-security", "").lower()
        assert "preload" not in r_https.headers.get("strict-transport-security", "").lower()

    # 3. Direct HTTPS, untrusted/ambiguous forwarded proto, and upstream deduplication.
    async def run_direct_and_dedup() -> None:
        mw_local = SecurityHeadersMiddleware(lambda s, r, sd: None, trust_proxy_headers=False)
        hdrs_https = await _invoke_security_mw(mw_local, "/health", scheme="https")
        sts_https = [v.decode("latin1") for k, v in hdrs_https if k.lower() == b"strict-transport-security"]
        assert sts_https == [HSTS_HEADER_VALUE]

        # Untrusted forwarded header on plain HTTP cannot enable HSTS.
        hdrs_spoof = await _invoke_security_mw(
            mw_local,
            "/health",
            scheme="http",
            req_headers=[(b"x-forwarded-proto", b"https")],
        )
        assert [v for k, v in hdrs_spoof if k.lower() == b"strict-transport-security"] == []

        # Trusted proxy with ambiguous comma-separated or duplicate X-Forwarded-Proto -> NO HSTS.
        mw_prod = SecurityHeadersMiddleware(lambda s, r, sd: None, trust_proxy_headers=True)
        for bad_proto_hdrs in (
            [(b"x-forwarded-proto", b"https, http")],
            [(b"x-forwarded-proto", b"https"), (b"x-forwarded-proto", b"https")],
            [(b"x-forwarded-proto", b"http")],
            [],
        ):
            hdrs_bad = await _invoke_security_mw(
                mw_prod,
                "/health",
                scheme="http",
                req_headers=bad_proto_hdrs,
            )
            assert [v for k, v in hdrs_bad if k.lower() == b"strict-transport-security"] == []

        # Case-insensitive single HTTPS value with trusted proxy emits HSTS.
        hdrs_upper = await _invoke_security_mw(
            mw_prod,
            "/health",
            scheme="http",
            req_headers=[(b"x-forwarded-proto", b"HTTPS")],
        )
        assert [v.decode("latin1") for k, v in hdrs_upper if k.lower() == b"strict-transport-security"] == [
            HSTS_HEADER_VALUE
        ]

        # Existing upstream HSTS is preserved without creating a duplicate header.
        hdrs_dup = await _invoke_security_mw(
            mw_prod,
            "/health",
            scheme="https",
            resp_headers=[
                (b"content-type", b"application/json"),
                (b"strict-transport-security", b"max-age=63072000"),
            ],
        )
        sts_dup = [v.decode("latin1") for k, v in hdrs_dup if k.lower() == b"strict-transport-security"]
        assert sts_dup == ["max-age=63072000"]

    asyncio.run(run_direct_and_dedup())


def test_scientific_html_report_allows_exact_production_origin_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CORS_ORIGINS",
        f"{APPROVED_PRODUCTION_REPORT_FRAME_ANCESTOR},http://localhost:3000,https://evil.example.com",
    )
    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    with TestClient(app) as tc:
        r_rep = tc.get(
            f"{REPORT_HTML_PATH}?include_xai_example=false&include_uncertainty_example=false"
        )
        assert r_rep.status_code == 200
        assert "x-frame-options" not in r_rep.headers
        assert r_rep.headers.get("x-content-type-options") == "nosniff"
        assert r_rep.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
        assert r_rep.headers.get("permissions-policy") == "camera=(), microphone=(), geolocation=()"
        csp = r_rep.headers.get("content-security-policy", "")
        assert f"frame-ancestors {APPROVED_PRODUCTION_REPORT_FRAME_ANCESTOR}" in csp
        assert "frame-ancestors 'none'" not in csp
        assert "localhost" not in csp
        assert "evil.example.com" not in csp
        assert "*" not in csp
        for directive in (
            "default-src 'none'",
            "style-src 'unsafe-inline'",
            "script-src 'unsafe-inline'",
            "img-src 'self' data:",
            "base-uri 'none'",
            "form-action 'none'",
        ):
            assert directive in csp

        # All other endpoints MUST retain X-Frame-Options: DENY.
        for path in ("/health", "/model/info", "/api/v2/reports/scientific", "/docs"):
            r_other = tc.get(path)
            assert r_other.status_code == 200, path
            assert r_other.headers.get("x-frame-options") == "DENY", path


@pytest.mark.parametrize(
    "bad_origin",
    [
        "",
        "   ",
        "*",
        "https://*",
        "https://evil.example.com",
        "http://localhost:3000",
        "https://exo-sight-mu.vercel.app/path",
        "https://exo-sight-mu.vercel.app?x=1",
        "https://exo-sight-mu.vercel.app#frag",
        "https://user:pass@exo-sight-mu.vercel.app",
        "https://exo-sight-mu.vercel.app; script-src *",
        "https://exo-sight-mu.vercel.app https://evil.example.com",
        "javascript://exo-sight-mu.vercel.app",
        "ftp://exo-sight-mu.vercel.app",
    ],
)
def test_invalid_or_unapproved_origins_fall_back_to_deny_and_none(
    monkeypatch: pytest.MonkeyPatch, bad_origin: str
) -> None:
    assert validate_frame_ancestors([bad_origin]) == ()
    monkeypatch.setenv("CORS_ORIGINS", bad_origin)
    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    with TestClient(app) as tc:
        r_rep = tc.get(
            f"{REPORT_HTML_PATH}?include_xai_example=false&include_uncertainty_example=false"
        )
        assert r_rep.status_code == 200
        assert r_rep.headers.get("x-frame-options") == "DENY"
        assert r_rep.headers.get("content-security-policy") == REPORT_HTML_CSP
