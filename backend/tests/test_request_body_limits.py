"""Regression tests for Phase S1R.4.4 streaming request-body size limits (F2)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (  # noqa: E402
    MAX_EXPLAIN_BODY_BYTES,
    MAX_PREDICTION_BODY_BYTES,
    MAX_UNCERTAINTY_BODY_BYTES,
)
from backend.app.main import create_app  # noqa: E402
from backend.app.middleware import BODY_LIMIT_ERROR_DETAIL  # noqa: E402

PROCESSED_VAL_X = PROJECT_ROOT / "data" / "processed" / "X_val.npy"


def _assert_security_headers_and_no_store(headers) -> None:  # type: ignore[no-untyped-def]
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    assert headers.get("x-frame-options") == "DENY"
    assert headers.get("permissions-policy") == "camera=(), microphone=(), geolocation=()"
    assert headers.get("cache-control") == "no-store"


async def _run_raw_asgi_post(
    app,  # type: ignore[no-untyped-def]
    path: str,
    chunks: list[bytes],
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Send a POST request directly through ASGI with full control over headers/chunks."""
    req_headers = list(headers or [(b"content-type", b"application/json")])
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": req_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    chunk_iter = iter(chunks)
    messages: list[dict] = []

    async def receive() -> dict:
        try:
            body = next(chunk_iter)
            return {"type": "http.request", "body": body, "more_body": True}
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        messages.append(message)

    await app(scope, receive, send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    resp_headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in start["headers"]}
    resp_body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return start["status"], resp_headers, resp_body


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://exosight.vercel.app,http://127.0.0.1:3000")
    return create_app(enable_lightcurve_lab=False, free_tier_mode=True)


@pytest.fixture()
def sample_val() -> np.ndarray:
    return np.load(PROCESSED_VAL_X)


@pytest.mark.parametrize(
    ("path", "limit"),
    [
        ("/predict", MAX_PREDICTION_BODY_BYTES),
        ("/api/v2/explain", MAX_EXPLAIN_BODY_BYTES),
        ("/api/v2/uncertainty", MAX_UNCERTAINTY_BODY_BYTES),
    ],
)
def test_oversized_content_length_returns_413_json_with_headers_and_cors(
    app, path: str, limit: int
) -> None:
    with TestClient(app):
        status, headers, body = asyncio.run(
            _run_raw_asgi_post(
                app,
                path,
                chunks=[b"{}"],
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", str(limit + 1).encode("ascii")),
                    (b"origin", b"https://exosight.vercel.app"),
                ],
            )
        )
    assert status == 413
    assert "application/json" in headers.get("content-type", "")
    assert json.loads(body) == {"detail": BODY_LIMIT_ERROR_DETAIL}
    _assert_security_headers_and_no_store(headers)
    assert headers.get("access-control-allow-origin") == "https://exosight.vercel.app"


def test_untrusted_origin_receives_no_acao_on_413(app) -> None:
    with TestClient(app):
        status, headers, body = asyncio.run(
            _run_raw_asgi_post(
                app,
                "/predict",
                chunks=[b"{}"],
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", str(MAX_PREDICTION_BODY_BYTES + 100).encode("ascii")),
                    (b"origin", b"https://untrusted.example.com"),
                ],
            )
        )
    assert status == 413
    assert json.loads(body) == {"detail": BODY_LIMIT_ERROR_DETAIL}
    _assert_security_headers_and_no_store(headers)
    assert "access-control-allow-origin" not in headers


def test_missing_content_length_streamed_oversized_body_returns_413(app) -> None:
    # No Content-Length header; stream exceeds 128 KiB across chunks.
    chunk = b" " * (64 * 1024)
    chunks = [b"{", chunk, chunk, b"x"]
    with TestClient(app):
        status, headers, body = asyncio.run(
            _run_raw_asgi_post(
                app,
                "/api/v2/explain",
                chunks=chunks,
                headers=[
                    (b"content-type", b"application/json"),
                    (b"origin", b"https://exosight.vercel.app"),
                ],
            )
        )
    assert status == 413
    assert "application/json" in headers.get("content-type", "")
    assert json.loads(body) == {"detail": BODY_LIMIT_ERROR_DETAIL}
    _assert_security_headers_and_no_store(headers)
    assert headers.get("access-control-allow-origin") == "https://exosight.vercel.app"


def test_misleading_small_content_length_rejected_at_runtime(app) -> None:
    # Claims Content-Length: 10, actually streams > 128 KiB.
    oversized = b" " * (MAX_UNCERTAINTY_BODY_BYTES + 16)
    with TestClient(app):
        status, headers, body = asyncio.run(
            _run_raw_asgi_post(
                app,
                "/api/v2/uncertainty",
                chunks=[oversized],
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", b"10"),
                ],
            )
        )
    assert status == 413
    assert json.loads(body) == {"detail": BODY_LIMIT_ERROR_DETAIL}
    _assert_security_headers_and_no_store(headers)


@pytest.mark.parametrize(
    ("path", "limit"),
    [
        ("/predict", MAX_PREDICTION_BODY_BYTES),
        ("/api/v2/explain", MAX_EXPLAIN_BODY_BYTES),
        ("/api/v2/uncertainty", MAX_UNCERTAINTY_BODY_BYTES),
    ],
)
def test_exact_limit_body_not_rejected_by_size_limiter(app, path: str, limit: int) -> None:
    exact_payload = b"{" + (b" " * (limit - 1))
    assert len(exact_payload) == limit
    with TestClient(app):
        status, _, _ = asyncio.run(
            _run_raw_asgi_post(
                app,
                path,
                chunks=[exact_payload],
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", str(limit).encode("ascii")),
                ],
            )
        )
    # Must pass size limiter and fail later at JSON parsing (422), NOT 413.
    assert status == 422


def test_valid_single_and_256_batch_predictions_succeed(app, sample_val: np.ndarray) -> None:
    with TestClient(app) as tc:
        r_single = tc.post("/predict", json={"window": sample_val[0].tolist()})
        assert r_single.status_code == 200
        assert r_single.json()["batch_size"] == 1

        batch_256 = [sample_val[i % len(sample_val)].tolist() for i in range(256)]
        raw_batch = json.dumps({"windows": batch_256}).encode("utf-8")
        assert len(raw_batch) <= MAX_PREDICTION_BODY_BYTES
        r_batch = tc.post(
            "/predict",
            content=raw_batch,
            headers={"Content-Type": "application/json"},
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["batch_size"] == 256
        assert len(r_batch.json()["predictions"]) == 256


def test_malformed_json_below_limit_preserves_422(app) -> None:
    with TestClient(app) as tc:
        resp = tc.post(
            "/predict",
            content=b"{malformed",
            headers={"Content-Type": "application/json"},
        )
    assert resp.status_code == 422
    _assert_security_headers_and_no_store(resp.headers)


def test_unrelated_routes_not_affected_by_body_limits(app) -> None:
    with TestClient(app) as tc:
        assert tc.get("/health").status_code == 200
        assert tc.get("/api/v2/comparison").status_code == 200
        status, _, _ = asyncio.run(
            _run_raw_asgi_post(
                app,
                "/does-not-exist",
                chunks=[b"{}"],
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", str(MAX_EXPLAIN_BODY_BYTES + 1024).encode("ascii")),
                ],
            )
        )
        assert status == 404


@pytest.mark.parametrize("bad_cl", [b"-1", b"-512", b"abc", b"12.5"])
def test_negative_and_malformed_content_length_rejected_as_400(app, bad_cl: bytes) -> None:
    with TestClient(app):
        status, headers, body = asyncio.run(
            _run_raw_asgi_post(
                app,
                "/predict",
                chunks=[b"{}"],
                headers=[
                    (b"content-type", b"application/json"),
                    (b"content-length", bad_cl),
                ],
            )
        )
    assert status == 400
    assert "application/json" in headers.get("content-type", "")
    assert "detail" in json.loads(body)
    _assert_security_headers_and_no_store(headers)
