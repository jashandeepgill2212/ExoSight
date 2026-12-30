"""Deterministic local ASGI tests for Phase S1R.4.6 RateLimitMiddleware (F1)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import create_app  # noqa: E402
from backend.app.middleware import (  # noqa: E402
    RATE_LIMIT_ERROR_DETAIL,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    classify_rate_limit_bucket,
    resolve_client_ip,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _ok_app(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
    resp = JSONResponse({"ok": True})
    await resp(scope, receive, send)


async def _asgi_request(
    app,  # type: ignore[no-untyped-def]
    method: str,
    path: str,
    *,
    client: tuple[str, int] | None = ("203.0.113.10", 12345),
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": list(headers or []),
        "client": client,
        "server": ("testserver", 80),
    }
    messages: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        messages.append(message)

    await app(scope, receive, send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    hdrs = {k.decode("latin1").lower(): v.decode("latin1") for k, v in start["headers"]}
    body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], hdrs, body


def _make_wrapped_app(clock: _FakeClock, **kwargs):  # type: ignore[no-untyped-def]
    limiter = RateLimitMiddleware(_ok_app, clock=clock, **kwargs)
    cors = CORSMiddleware(
        limiter,
        allow_origins=["https://exosight.vercel.app"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    return SecurityHeadersMiddleware(cors), limiter


def test_requests_below_at_and_above_limit_plus_headers() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, general_limit=3, window_seconds=60.0)

    for expected_rem in ("2", "1", "0"):
        status, hdrs, _ = asyncio.run(_asgi_request(app, "GET", "/model/info"))
        assert status == 200
        assert hdrs.get("x-ratelimit-limit") == "3"
        assert hdrs.get("x-ratelimit-remaining") == expected_rem

    status, hdrs, body = asyncio.run(_asgi_request(app, "GET", "/model/info"))
    assert status == 429
    assert json.loads(body) == {"detail": RATE_LIMIT_ERROR_DETAIL}
    assert hdrs.get("x-ratelimit-limit") == "3"
    assert hdrs.get("x-ratelimit-remaining") == "0"
    assert hdrs.get("cache-control") == "no-store"
    retry_after = int(hdrs["retry-after"])
    assert retry_after == 20  # 1 token refills every 20s for 3/60s.
    # Never leak client IP or internal bucket key.
    assert b"203.0.113.10" not in body
    assert b"general" not in body


def test_deterministic_token_refill_via_injected_clock() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, predict_limit=2, window_seconds=60.0)

    assert asyncio.run(_asgi_request(app, "POST", "/predict"))[0] == 200
    assert asyncio.run(_asgi_request(app, "POST", "/predict"))[0] == 200
    status, hdrs, _ = asyncio.run(_asgi_request(app, "POST", "/predict"))
    assert status == 429
    assert int(hdrs["retry-after"]) == 30

    # Advancing 29s is still not enough for one token.
    clock.advance(29.0)
    status, hdrs, _ = asyncio.run(_asgi_request(app, "POST", "/predict"))
    assert status == 429
    assert int(hdrs["retry-after"]) == 1

    # Advancing 1 more second (30s total) refills exactly 1 token.
    clock.advance(1.0)
    status, hdrs, _ = asyncio.run(_asgi_request(app, "POST", "/predict"))
    assert status == 200
    assert hdrs.get("x-ratelimit-remaining") == "0"


def test_independent_client_ip_quotas() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, predict_limit=1, window_seconds=60.0)

    assert asyncio.run(_asgi_request(app, "POST", "/predict", client=("198.51.100.1", 1000)))[0] == 200
    assert asyncio.run(_asgi_request(app, "POST", "/predict", client=("198.51.100.1", 1001)))[0] == 429
    # Different IP has its own independent bucket.
    assert asyncio.run(_asgi_request(app, "POST", "/predict", client=("198.51.100.2", 1000)))[0] == 200


def test_independent_buckets_and_no_double_charging() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(
        clock, general_limit=2, predict_limit=2, expensive_limit=2, window_seconds=60.0
    )

    # Exhaust predict bucket; general and expensive must remain intact.
    assert asyncio.run(_asgi_request(app, "POST", "/predict"))[0] == 200
    assert asyncio.run(_asgi_request(app, "POST", "/predict"))[0] == 200
    assert asyncio.run(_asgi_request(app, "POST", "/predict"))[0] == 429

    assert asyncio.run(_asgi_request(app, "GET", "/api/v2/comparison"))[0] == 200
    assert asyncio.run(_asgi_request(app, "GET", "/api/v2/data-quality"))[0] == 200
    assert asyncio.run(_asgi_request(app, "GET", "/api/v2/explorer"))[0] == 429

    assert asyncio.run(_asgi_request(app, "POST", "/api/v2/explain"))[0] == 200
    assert asyncio.run(_asgi_request(app, "POST", "/api/v2/uncertainty"))[0] == 200
    assert asyncio.run(_asgi_request(app, "GET", "/api/v2/reports/scientific"))[0] == 429


def test_all_four_expensive_routes_share_bucket_and_exact_matching() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, expensive_limit=4, window_seconds=60.0)

    assert asyncio.run(_asgi_request(app, "POST", "/api/v2/explain"))[0] == 200
    assert asyncio.run(_asgi_request(app, "POST", "/api/v2/uncertainty"))[0] == 200
    assert asyncio.run(_asgi_request(app, "GET", "/api/v2/reports/scientific"))[0] == 200
    assert asyncio.run(_asgi_request(app, "GET", "/api/v2/reports/scientific/html"))[0] == 200
    assert asyncio.run(_asgi_request(app, "GET", "/api/v2/reports/scientific/html"))[0] == 429

    # Dynamic/extra paths must not accidentally classify into exact buckets.
    assert classify_rate_limit_bucket("GET", "/health/extra") == "general"
    assert classify_rate_limit_bucket("POST", "/predict/extra") == "general"
    assert classify_rate_limit_bucket("POST", "/api/v2/explain/extra") == "general"
    assert classify_rate_limit_bucket("GET", "/api/v2/uncertainty/samples") == "general"
    assert classify_rate_limit_bucket("GET", "/health") is None
    assert classify_rate_limit_bucket("OPTIONS", "/predict") is None


def test_health_and_options_exempt() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, general_limit=1, predict_limit=1, expensive_limit=1)

    for _ in range(10):
        assert asyncio.run(_asgi_request(app, "GET", "/health"))[0] == 200
        status, _, _ = asyncio.run(
            _asgi_request(
                app,
                "OPTIONS",
                "/predict",
                headers=[
                    (b"origin", b"https://exosight.vercel.app"),
                    (b"access-control-request-method", b"POST"),
                ],
            )
        )
        assert status == 200


def test_missing_or_malformed_client_address_uses_fallback() -> None:
    assert resolve_client_ip({"type": "http", "headers": [], "client": None}) == "unknown"
    assert resolve_client_ip({"type": "http", "headers": [], "client": ("not-an-ip", 80)}) == "unknown"
    assert resolve_client_ip({"type": "http", "headers": []}) == "unknown"


def test_spoofed_forwarding_headers_ignored_when_trust_disabled() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, predict_limit=1, trust_proxy_headers=False)

    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=("192.0.2.5", 5000),
                headers=[(b"x-forwarded-for", b"198.51.100.1"), (b"cf-connecting-ip", b"198.51.100.2")],
            )
        )[0]
        == 200
    )
    # Changing spoofed headers must NOT grant a fresh quota.
    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=("192.0.2.5", 5001),
                headers=[(b"x-forwarded-for", b"198.51.100.99"), (b"cf-connecting-ip", b"198.51.100.88")],
            )
        )[0]
        == 429
    )


def test_trusted_proxy_header_parsing_and_malformed_fallback() -> None:
    # Valid single IPv4 CF-Connecting-IP is accepted when explicitly trusted.
    scope_cf_v4 = {
        "type": "http",
        "client": ("10.0.0.1", 80),
        "headers": [
            (b"cf-connecting-ip", b"198.51.100.42"),
            (b"x-forwarded-for", b"203.0.113.1, 198.51.100.42"),
        ],
    }
    assert resolve_client_ip(scope_cf_v4, trust_proxy_headers=True) == "198.51.100.42"

    # Valid single IPv6 CF-Connecting-IP is accepted and canonicalized.
    scope_cf_v6 = {
        "type": "http",
        "client": ("10.0.0.1", 80),
        "headers": [(b"cf-connecting-ip", b"2001:0db8:0000:0000::1")],
    }
    assert resolve_client_ip(scope_cf_v6, trust_proxy_headers=True) == "2001:db8::1"

    # Missing CF-Connecting-IP falls back to ASGI client IP, NEVER X-Forwarded-For / X-Real-IP.
    scope_missing_cf = {
        "type": "http",
        "client": ("10.0.0.1", 80),
        "headers": [
            (b"x-forwarded-for", b"198.51.100.77, 203.0.113.9"),
            (b"x-real-ip", b"198.51.100.88"),
        ],
    }
    assert resolve_client_ip(scope_missing_cf, trust_proxy_headers=True, trusted_proxy_hops=2) == "10.0.0.1"
    assert resolve_client_ip(scope_missing_cf, trust_proxy_headers=True, trusted_proxy_hops=1) == "10.0.0.1"

    # Comma-separated, duplicate, empty, or malformed CF-Connecting-IP values are rejected.
    for bad_cf_headers in (
        [(b"cf-connecting-ip", b"")],
        [(b"cf-connecting-ip", b"   ")],
        [(b"cf-connecting-ip", b"not-an-ip")],
        [(b"cf-connecting-ip", b"999.1.1.1")],
        [(b"cf-connecting-ip", b"198.51.100.1, 198.51.100.2")],
        [(b"cf-connecting-ip", b"198.51.100.1"), (b"cf-connecting-ip", b"198.51.100.2")],
        [(b"cf-connecting-ip", b"bad,ip"), (b"x-forwarded-for", b"198.51.100.55")],
    ):
        scope_bad = {
            "type": "http",
            "client": ("192.0.2.15", 80),
            "headers": bad_cf_headers,
        }
        assert resolve_client_ip(scope_bad, trust_proxy_headers=True) == "192.0.2.15"

    scope_bad_all = {
        "type": "http",
        "client": ("bad-client", 80),
        "headers": [(b"cf-connecting-ip", b"garbage"), (b"x-forwarded-for", b"198.51.100.9")],
    }
    assert resolve_client_ip(scope_bad_all, trust_proxy_headers=True) == "unknown"


def test_different_cf_client_ips_isolated_and_xff_spoof_blocked_behind_proxy() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, predict_limit=1, window_seconds=60.0, trust_proxy_headers=True)
    proxy_client = ("10.0.0.1", 5000)

    # Two distinct valid CF-Connecting-IP visitors behind the same proxy IP get independent buckets.
    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=proxy_client,
                headers=[(b"cf-connecting-ip", b"198.51.100.10")],
            )
        )[0]
        == 200
    )
    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=proxy_client,
                headers=[(b"cf-connecting-ip", b"198.51.100.10")],
            )
        )[0]
        == 429
    )
    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=proxy_client,
                headers=[(b"cf-connecting-ip", b"2001:db8::20")],
            )
        )[0]
        == 200
    )

    # Without a valid CF-Connecting-IP, varying X-Forwarded-For cannot spoof a fresh bucket.
    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=proxy_client,
                headers=[(b"x-forwarded-for", b"198.51.100.101")],
            )
        )[0]
        == 200
    )
    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=proxy_client,
                headers=[
                    (b"cf-connecting-ip", b"not-valid"),
                    (b"x-forwarded-for", b"198.51.100.102"),
                ],
            )
        )[0]
        == 429
    )


def test_concurrent_requests_respect_capacity() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, expensive_limit=5, window_seconds=60.0)

    async def burst() -> list[int]:
        results = await asyncio.gather(
            *[_asgi_request(app, "POST", "/api/v2/explain") for _ in range(12)]
        )
        return [r[0] for r in results]

    statuses = asyncio.run(burst())
    assert statuses.count(200) == 5
    assert statuses.count(429) == 7


def test_cleanup_prunes_refilled_entries_and_caps_at_10000_lru() -> None:
    clock = _FakeClock()
    app, limiter = _make_wrapped_app(
        clock,
        general_limit=2,
        window_seconds=60.0,
        max_keys=10_000,
        cleanup_interval=256,
        cleanup_scan_limit=512,
    )

    # Populate 100 entries, advance past full refill window, trigger periodic cleanup.
    for i in range(100):
        asyncio.run(_asgi_request(app, "GET", "/model/info", client=(f"10.1.0.{i}", 1000)))
    assert len(limiter._buckets) == 100

    clock.advance(65.0)
    # Trigger cleanup check at request 256 using a single fresh IP (0..155 stay on one key).
    for _ in range(156):
        asyncio.run(_asgi_request(app, "GET", "/model/info", client=("10.9.9.9", 1000)))
    # All 100 idle keys should have been pruned.
    assert ("general", "10.1.0.0") not in limiter._buckets
    assert len(limiter._buckets) == 1

    # Hard cap verification: 10,250 distinct IPs must never exceed 10,000 stored keys.
    for i in range(10_250):
        a = (i // 256) % 256
        b = i % 256
        limiter._consume_token("general", f"172.16.{a}.{b}")
    assert len(limiter._buckets) <= 10_000
    assert len(limiter._buckets) == 10_000

    # Deterministic LRU eviction verification on small cap.
    small_clock = _FakeClock()
    _, small = _make_wrapped_app(small_clock, general_limit=5, max_keys=2, cleanup_interval=999)
    small._consume_token("general", "198.51.100.1")
    small._consume_token("general", "198.51.100.2")
    # Touch key 1 so key 2 becomes LRU.
    small._consume_token("general", "198.51.100.1")
    small._consume_token("general", "198.51.100.3")
    assert list(small._buckets.keys()) == [
        ("general", "198.51.100.1"),
        ("general", "198.51.100.3"),
    ]


def test_429_retains_security_headers_and_cors_behavior() -> None:
    clock = _FakeClock()
    app, _ = _make_wrapped_app(clock, predict_limit=1, window_seconds=60.0)

    # First call succeeds for allowed origin.
    assert (
        asyncio.run(
            _asgi_request(
                app,
                "POST",
                "/predict",
                client=("203.0.113.50", 1234),
                headers=[(b"origin", b"https://exosight.vercel.app")],
            )
        )[0]
        == 200
    )

    # Second call returns 429 with security headers + ACAO for allowed origin.
    status, hdrs, _ = asyncio.run(
        _asgi_request(
            app,
            "POST",
            "/predict",
            client=("203.0.113.50", 1234),
            headers=[(b"origin", b"https://exosight.vercel.app")],
        )
    )
    assert status == 429
    assert hdrs.get("x-content-type-options") == "nosniff"
    assert hdrs.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert hdrs.get("x-frame-options") == "DENY"
    assert hdrs.get("permissions-policy") == "camera=(), microphone=(), geolocation=()"
    assert hdrs.get("cache-control") == "no-store"
    assert hdrs.get("access-control-allow-origin") == "https://exosight.vercel.app"

    # Untrusted origin receives 429 with security headers and NO ACAO.
    status_bad, hdrs_bad, _ = asyncio.run(
        _asgi_request(
            app,
            "POST",
            "/predict",
            client=("203.0.113.50", 1234),
            headers=[(b"origin", b"https://evil.example.com")],
        )
    )
    assert status_bad == 429
    assert hdrs_bad.get("x-content-type-options") == "nosniff"
    assert hdrs_bad.get("cache-control") == "no-store"
    assert "access-control-allow-origin" not in hdrs_bad


def test_full_app_integration_rate_limit_before_body_limit_and_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://exosight.vercel.app")
    monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    win = np.load(PROJECT_ROOT / "data" / "processed" / "X_val.npy")[0].tolist()

    with TestClient(app) as tc:
        # Health stays exempt and returns security headers.
        h = tc.get("/health")
        assert h.status_code == 200
        assert h.headers.get("x-content-type-options") == "nosniff"
        assert "x-ratelimit-limit" not in h.headers

        # Real prediction works with rate-limit headers.
        r = tc.post("/predict", json={"window": win})
        assert r.status_code == 200
        assert r.headers.get("x-ratelimit-limit") == "20"
        assert r.headers.get("x-ratelimit-remaining") == "19"
        assert r.headers.get("cache-control") == "no-store"
        assert r.headers.get("x-content-type-options") == "nosniff"

        # Exhaust remaining 19 predict tokens with invalid JSON (never touches model CPU).
        for _ in range(19):
            assert tc.post("/predict", content=b"{bad", headers={"Content-Type": "application/json"}).status_code == 422

        # 21st request (even with oversized Content-Length!) must hit 429 BEFORE body limiter.
        blocked = tc.post(
            "/predict",
            content=b"{}",
            headers={
                "Content-Type": "application/json",
                "Content-Length": "99999999",
                "Origin": "https://exosight.vercel.app",
            },
        )
        assert blocked.status_code == 429
        assert blocked.json() == {"detail": RATE_LIMIT_ERROR_DETAIL}
        assert blocked.headers.get("access-control-allow-origin") == "https://exosight.vercel.app"
        assert blocked.headers.get("x-content-type-options") == "nosniff"
        assert blocked.headers.get("cache-control") == "no-store"
