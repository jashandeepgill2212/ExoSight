"""Centralized configuration paths and constants for the FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "ml" / "checkpoints" / "best_cnn_model.pt"
DEFAULT_MODEL_CONFIG_PATH = PROJECT_ROOT / "ml" / "checkpoints" / "model_config.json"
DEFAULT_PREPROCESSING_CONFIG_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessing_config.json"
DEFAULT_PREPROCESSING_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessing_report.json"
DEFAULT_EVALUATION_REPORT_PATH = PROJECT_ROOT / "ml" / "evaluation" / "evaluation_report.json"

API_TITLE = "Intelligent Exoplanet Detection & Classification API"
API_VERSION = "0.6.0"

EXPECTED_IN_CHANNELS = 2
EXPECTED_SEQ_LENGTH = 101
DEFAULT_THRESHOLD = 0.50
MAX_BATCH_SIZE = 256

# Per-endpoint HTTP request body size limits (bytes) — Phase S1R.4.4 / F2.
MAX_PREDICTION_BODY_BYTES = 2 * 1024 * 1024
MAX_EXPLAIN_BODY_BYTES = 128 * 1024
MAX_UNCERTAINTY_BODY_BYTES = 128 * 1024

# Per-IP in-memory token-bucket rate limits — Phase S1R.4.6 / F1.
RATE_LIMIT_WINDOW_SECONDS = 60.0
RATE_LIMIT_GENERAL_PER_MIN = 60
RATE_LIMIT_PREDICT_PER_MIN = 20
RATE_LIMIT_EXPENSIVE_PER_MIN = 10
MAX_RATE_LIMIT_KEYS = 10_000

# Per-process concurrency cap for expensive analysis/report routes — Phase S1R.4.8 / F4.
MAX_CONCURRENT_EXPENSIVE_REQUESTS = 1

CLASS_LABELS: dict[int, str] = {
    0: "FALSE POSITIVE",
    1: "CONFIRMED",
}

SCREENING_DISCLAIMER = (
    "This prediction is an automated screening score from an experimental 1D CNN "
    "trained on a small pilot subset (99 Kepler targets). It is NOT scientific "
    "confirmation of an exoplanet and does not rule out astrophysical false positives."
)


DEFAULT_LOCAL_CORS_ORIGINS: list[str] = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

LIGHTCURVE_LAB_DISABLED_DETAIL = (
    "This feature requires the full raw Kepler DR25 light-curve NPZ archive "
    "(~445 MB) and heavy astronomical processing libraries, which are disabled "
    "on the free hosting profile. Complete functionality remains available when "
    "running ExoSight locally with ENABLE_LIGHTCURVE_LAB=true."
)


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def is_free_tier_mode() -> bool:
    """Return True when constrained free-tier memory/cache limits are enabled."""
    return _parse_bool_env("FREE_TIER_MODE", default=False)


def is_lightcurve_lab_enabled() -> bool:
    """Return True when raw-NPZ Transit Lab and Diagnostics should be loaded."""
    return _parse_bool_env("ENABLE_LIGHTCURVE_LAB", default=True)


def get_cors_origins() -> list[str]:
    """Resolve allowed CORS origins from CORS_ORIGINS env var or local defaults.

    Filters out blank entries and never enables wildcard origins with credentials.
    """
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_LOCAL_CORS_ORIGINS)
    origins = [
        origin.strip().rstrip("/")
        for origin in raw.split(",")
        if origin.strip() and origin.strip() != "*"
    ]
    return origins if origins else list(DEFAULT_LOCAL_CORS_ORIGINS)


def get_checkpoint_path() -> Path:
    """Resolve checkpoint path from env override or default project location."""
    override = os.environ.get("EXOPLANET_CHECKPOINT_PATH", "").strip()
    if override:
        return Path(override)
    return DEFAULT_CHECKPOINT_PATH


def get_model_config_path() -> Path:
    override = os.environ.get("EXOPLANET_MODEL_CONFIG_PATH", "").strip()
    if override:
        return Path(override)
    return DEFAULT_MODEL_CONFIG_PATH


def is_proxy_headers_trusted() -> bool:
    """Return True only when explicitly configured behind Cloudflare/Render.

    Defaults to False so forwarding headers are never trusted for local/direct
    requests. When True (set in Render production via render.yaml), rate
    limiting trusts only a single validated ``CF-Connecting-IP`` header and
    never falls back to caller-supplied ``X-Forwarded-For`` values.
    """
    return _parse_bool_env("TRUST_PROXY_HEADERS", default=False)


def get_trusted_proxy_hops() -> int:
    """Retained for backward compatibility; unused by client-IP resolution.

    Since Phase S1R.4.11, ``resolve_client_ip()`` no longer selects entries
    from ``X-Forwarded-For`` using hop counts.
    """
    raw = os.environ.get("TRUSTED_PROXY_HOPS", "").strip()
    if not raw:
        return 1
    try:
        hops = int(raw)
    except ValueError:
        return 1
    return max(1, hops)


def get_max_concurrent_expensive() -> int:
    """Return validated max simultaneous expensive operations (default 1, min 1).

    Malformed, zero, or negative values safely fall back to
    ``MAX_CONCURRENT_EXPENSIVE_REQUESTS`` so concurrency is never unlimited.
    """
    raw = os.environ.get("MAX_CONCURRENT_EXPENSIVE_REQUESTS", "").strip()
    if not raw:
        return MAX_CONCURRENT_EXPENSIVE_REQUESTS
    try:
        value = int(raw)
    except ValueError:
        return MAX_CONCURRENT_EXPENSIVE_REQUESTS
    if value < 1:
        return MAX_CONCURRENT_EXPENSIVE_REQUESTS
    return value
