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
