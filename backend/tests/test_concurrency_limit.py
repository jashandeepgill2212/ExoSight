"""Deterministic local ASGI tests for Phase S1R.4.8 ConcurrencyLimitMiddleware (F4)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (  # noqa: E402
    MAX_CONCURRENT_EXPENSIVE_REQUESTS,
    get_max_concurrent_expensive,
)
from backend.app.main import create_app  # noqa: E402
from backend.app.middleware import (  # noqa: E402
    CONCURRENCY_BUSY_DETAIL,
    CONCURRENCY_RETRY_AFTER_SECONDS,
    RATE_LIMIT_ERROR_DETAIL,
    ConcurrencyLimitMiddleware,
    RateLimitMiddleware,
    RequestBodyLimitMiddleware,
    SecurityHeadersMiddleware,
)

EXPENSIVE_ROUTES = [
    ("POST", "/api/v2/explain"),
    ("POST", "/api/v2/uncertainty"),
    ("GET", "/api/v2/reports/scientific"),
    ("GET", "/api/v2/reports/scientific/html"),
]


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


async def _send_asgi(
    app,  # type: ignore[no-untyped-def]
    method: str,
    path: str,
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
    client: tuple[str, int] = ("203.0.113.10", 12345),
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


def _build_stack(inner_app, *, max_concurrent: int = 1, expensive_limit: int = 10):  # type: ignore[no-untyped-def]
    body_mw = RequestBodyLimitMiddleware(
        inner_app,
        path_limits={
            "/predict": 2 * 1024 * 1024,
            "/api/v2/explain": 128 * 1024,
            "/api/v2/uncertainty": 128 * 1024,
        },
    )
    conc_mw = ConcurrencyLimitMiddleware(body_mw, max_concurrent=max_concurrent)
    rate_mw = RateLimitMiddleware(
        conc_mw,
        general_limit=60,
        predict_limit=20,
        expensive_limit=expensive_limit,
        window_seconds=60.0,
        clock=_FakeClock(),
    )
    cors_mw = CORSMiddleware(
        rate_mw,
        allow_origins=["https://exosight.vercel.app"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    sec_mw = SecurityHeadersMiddleware(cors_mw)
    return sec_mw, conc_mw


def test_config_default_and_invalid_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert MAX_CONCURRENT_EXPENSIVE_REQUESTS == 1
    monkeypatch.delenv("MAX_CONCURRENT_EXPENSIVE_REQUESTS", raising=False)
    assert get_max_concurrent_expensive() == 1

    for bad in ("0", "-1", "-5", "abc", "1.5", "   "):
        monkeypatch.setenv("MAX_CONCURRENT_EXPENSIVE_REQUESTS", bad)
        assert get_max_concurrent_expensive() == 1

    monkeypatch.setenv("MAX_CONCURRENT_EXPENSIVE_REQUESTS", "2")
    assert get_max_concurrent_expensive() == 2

    with pytest.raises(ValueError):
        ConcurrencyLimitMiddleware(_send_asgi, max_concurrent=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ConcurrencyLimitMiddleware(_send_asgi, max_concurrent=-1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ConcurrencyLimitMiddleware(_send_asgi, max_concurrent=True)  # type: ignore[arg-type]


def test_single_admitted_concurrent_rejected_503_headers_cors_and_recovery() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def gated_app(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if scope["path"] == "/api/v2/explain":
            entered.set()
            await release.wait()
        await JSONResponse({"ok": True, "path": scope["path"]})(scope, receive, send)

    app, conc = _build_stack(gated_app, max_concurrent=1)

    async def scenario() -> None:
        first_task = asyncio.create_task(
            _send_asgi(app, "POST", "/api/v2/explain", headers=[(b"origin", b"https://exosight.vercel.app")])
        )
        await entered.wait()
        assert conc.in_flight == 1

        # Second simultaneous expensive request (allowed origin) -> immediate 503.
        st_503, hdrs_503, body_503 = await _send_asgi(
            app,
            "POST",
            "/api/v2/uncertainty",
            headers=[(b"origin", b"https://exosight.vercel.app")],
        )
        assert st_503 == 503
        assert "application/json" in hdrs_503.get("content-type", "")
        assert json.loads(body_503) == {"detail": CONCURRENCY_BUSY_DETAIL}
        assert hdrs_503.get("retry-after") == CONCURRENCY_RETRY_AFTER_SECONDS
        assert hdrs_503.get("cache-control") == "no-store"
        assert hdrs_503.get("x-content-type-options") == "nosniff"
        assert hdrs_503.get("referrer-policy") == "strict-origin-when-cross-origin"
        assert hdrs_503.get("x-frame-options") == "DENY"
        assert hdrs_503.get("permissions-policy") == "camera=(), microphone=(), geolocation=()"
        assert hdrs_503.get("access-control-allow-origin") == "https://exosight.vercel.app"

        # Untrusted origin receives 503 with NO Access-Control-Allow-Origin.
        st_bad, hdrs_bad, _ = await _send_asgi(
            app,
            "GET",
            "/api/v2/reports/scientific",
            headers=[(b"origin", b"https://evil.example.com")],
        )
        assert st_bad == 503
        assert hdrs_bad.get("x-content-type-options") == "nosniff"
        assert "access-control-allow-origin" not in hdrs_bad

        # Ungated routes remain accessible while expensive slot is occupied.
        assert (await _send_asgi(app, "POST", "/predict"))[0] == 200
        assert (await _send_asgi(app, "GET", "/health"))[0] == 200
        assert (await _send_asgi(app, "GET", "/api/v2/comparison"))[0] == 200
        st_opt, _, _ = await _send_asgi(
            app,
            "OPTIONS",
            "/api/v2/explain",
            headers=[
                (b"origin", b"https://exosight.vercel.app"),
                (b"access-control-request-method", b"POST"),
            ],
        )
        assert st_opt == 200

        # Release first request and confirm clean slot recovery.
        release.set()
        st_first, _, _ = await first_task
        assert st_first == 200
        assert conc.in_flight == 0

        # Next request succeeds immediately after completion.
        st_next, _, _ = await _send_asgi(app, "GET", "/api/v2/reports/scientific/html")
        assert st_next == 200
        assert conc.in_flight == 0

    asyncio.run(scenario())


def test_all_four_protected_routes_share_single_pool() -> None:
    for active_method, active_path in EXPENSIVE_ROUTES:
        entered = asyncio.Event()
        release = asyncio.Event()

        async def gated_app(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
            if (scope["method"], scope["path"]) == (active_method, active_path):
                entered.set()
                await release.wait()
            await JSONResponse({"ok": True})(scope, receive, send)

        app, conc = _build_stack(gated_app, max_concurrent=1)

        async def scenario() -> None:
            t = asyncio.create_task(_send_asgi(app, active_method, active_path))
            await entered.wait()
            assert conc.in_flight == 1
            for other_method, other_path in EXPENSIVE_ROUTES:
                st, _, _ = await _send_asgi(app, other_method, other_path)
                assert st == 503, f"Expected 503 for {other_method} {other_path} while {active_method} {active_path} active"
            release.set()
            assert (await t)[0] == 200
            assert conc.in_flight == 0

        asyncio.run(scenario())


def test_slot_released_on_exception_and_cancellation_never_negative() -> None:
    async def failing_app(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    app_err, conc_err = _build_stack(failing_app, max_concurrent=1)

    async def err_scenario() -> None:
        with pytest.raises(RuntimeError, match="boom"):
            await _send_asgi(app_err, "POST", "/api/v2/explain")
        assert conc_err.in_flight == 0

    asyncio.run(err_scenario())

    entered = asyncio.Event()
    never_release = asyncio.Event()

    async def hanging_app(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        entered.set()
        await never_release.wait()

    app_cancel, conc_cancel = _build_stack(hanging_app, max_concurrent=1)

    async def cancel_scenario() -> None:
        task = asyncio.create_task(_send_asgi(app_cancel, "POST", "/api/v2/uncertainty"))
        await entered.wait()
        assert conc_cancel.in_flight == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert conc_cancel.in_flight == 0

    asyncio.run(cancel_scenario())


def test_rate_limit_takes_precedence_over_concurrency_503() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def gated_app(scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        entered.set()
        await release.wait()
        await JSONResponse({"ok": True})(scope, receive, send)

    # expensive_limit=1 so the 2nd request from the same IP is BOTH over quota AND concurrent.
    app, conc = _build_stack(gated_app, max_concurrent=1, expensive_limit=1)

    async def scenario() -> None:
        t = asyncio.create_task(_send_asgi(app, "POST", "/api/v2/explain"))
        await entered.wait()
        assert conc.in_flight == 1

        st, hdrs, body = await _send_asgi(app, "POST", "/api/v2/explain")
        assert st == 429
        assert json.loads(body) == {"detail": RATE_LIMIT_ERROR_DETAIL}
        assert hdrs.get("cache-control") == "no-store"

        release.set()
        assert (await t)[0] == 200
        assert conc.in_flight == 0

    asyncio.run(scenario())


def test_real_app_middleware_order_verified() -> None:
    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    # Starlette stores user_middleware outermost-first (index 0 = outermost).
    names = [m.cls.__name__ for m in app.user_middleware]
    assert names == [
        "SecurityHeadersMiddleware",
        "CORSMiddleware",
        "RateLimitMiddleware",
        "ConcurrencyLimitMiddleware",
        "RequestBodyLimitMiddleware",
    ]
