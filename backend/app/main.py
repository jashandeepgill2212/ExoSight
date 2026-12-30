"""FastAPI application entrypoint for Exoplanet Detection & Classification."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import (
    API_TITLE,
    API_VERSION,
    DEFAULT_EVALUATION_REPORT_PATH,
    DEFAULT_PREPROCESSING_REPORT_PATH,
    LIGHTCURVE_LAB_DISABLED_DETAIL,
    MAX_EXPLAIN_BODY_BYTES,
    MAX_PREDICTION_BODY_BYTES,
    MAX_RATE_LIMIT_KEYS,
    MAX_UNCERTAINTY_BODY_BYTES,
    RATE_LIMIT_EXPENSIVE_PER_MIN,
    RATE_LIMIT_GENERAL_PER_MIN,
    RATE_LIMIT_PREDICT_PER_MIN,
    RATE_LIMIT_WINDOW_SECONDS,
    SCREENING_DISCLAIMER,
    get_checkpoint_path,
    get_cors_origins,
    get_max_concurrent_expensive,
    get_model_config_path,
    get_trusted_proxy_hops,
    is_free_tier_mode,
    is_lightcurve_lab_enabled,
    is_proxy_headers_trusted,
)
from backend.app.middleware import (
    ConcurrencyLimitMiddleware,
    RateLimitMiddleware,
    RequestBodyLimitMiddleware,
    SecurityHeadersMiddleware,
    apply_security_headers,
    resolve_is_https_request,
    validate_frame_ancestors,
)
from backend.app.routes import (
    comparison_v2,
    explain_v2,
    explorer_v2,
    health,
    model_info,
    prediction,
    quality_v2,
    reports_v2,
    uncertainty_v2,
)
from backend.app.services.catalog_service_v2 import CatalogServiceV2
from backend.app.services.comparison_service_v2 import ComparisonServiceV2
from backend.app.services.model_service import ModelService
from backend.app.services.quality_monitor_v2 import QualityMonitorServiceV2
from backend.app.services.report_service_v2 import ReportServiceV2
from backend.app.services.uncertainty_service_v2 import UncertaintyServiceV2
from backend.app.services.xai_service_v2 import XAIServiceV2

logger = logging.getLogger(__name__)


def _build_disabled_lab_routers() -> tuple[APIRouter, APIRouter]:
    """Return honest HTTP 503 stub routers without importing heavy lab libraries."""
    disabled_payload = lambda feature: JSONResponse(
        status_code=503,
        content={
            "detail": LIGHTCURVE_LAB_DISABLED_DETAIL,
            "feature": feature,
            "available": False,
            "reason": "disabled_on_free_tier",
        },
    )

    transit_stub = APIRouter(
        prefix="/api/v2/transit-lab",
        tags=["V2 Transit Analysis Laboratory"],
    )

    @transit_stub.get(
        "/targets",
        summary="List locally available Track A and Track B light-curve targets (disabled on free tier)",
    )
    def list_lab_targets_disabled() -> JSONResponse:
        return disabled_payload("transit_lab")

    @transit_stub.get(
        "/{koi_id}/lightcurve",
        summary="Retrieve light-curve representations (disabled on free tier)",
    )
    def get_target_lightcurve_disabled(koi_id: str) -> JSONResponse:
        return disabled_payload("transit_lab")

    diag_stub = APIRouter(
        prefix="/api/v2/diagnostics",
        tags=["V2 False-Positive Diagnostics"],
    )

    @diag_stub.get(
        "/{koi_id}",
        summary="Compute heuristic astrophysical screening indicators (disabled on free tier)",
    )
    def get_target_diagnostics_disabled(koi_id: str) -> JSONResponse:
        return disabled_payload("diagnostics")

    return transit_stub, diag_stub


def create_app(
    checkpoint_path: Optional[Path] = None,
    model_config_path: Optional[Path] = None,
    preprocessing_report_path: Optional[Path] = None,
    evaluation_report_path: Optional[Path] = None,
    enable_lightcurve_lab: Optional[bool] = None,
    free_tier_mode: Optional[bool] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with startup model loading."""
    resolved_ckpt = checkpoint_path if checkpoint_path is not None else get_checkpoint_path()
    resolved_mcfg = model_config_path if model_config_path is not None else get_model_config_path()
    resolved_prep = (
        preprocessing_report_path
        if preprocessing_report_path is not None
        else DEFAULT_PREPROCESSING_REPORT_PATH
    )
    resolved_eval = (
        evaluation_report_path
        if evaluation_report_path is not None
        else DEFAULT_EVALUATION_REPORT_PATH
    )
    lab_enabled = (
        is_lightcurve_lab_enabled()
        if enable_lightcurve_lab is None
        else bool(enable_lightcurve_lab)
    )
    constrained_mode = is_free_tier_mode() if free_tier_mode is None else bool(free_tier_mode)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        service = ModelService(
            checkpoint_path=resolved_ckpt,
            model_config_path=resolved_mcfg,
            preprocessing_report_path=resolved_prep,
            evaluation_report_path=resolved_eval,
            device="cpu",
        )
        service.load()
        application.state.model_service = service
        application.state.free_tier_mode = constrained_mode
        application.state.lightcurve_lab_enabled = lab_enabled

        # Additive read-only V2 services (failures never degrade v1 endpoints).
        catalog_v2 = CatalogServiceV2()
        catalog_v2.load()
        application.state.catalog_service_v2 = catalog_v2
        application.state.comparison_service_v2 = ComparisonServiceV2()
        application.state.quality_monitor_service_v2 = QualityMonitorServiceV2()

        if lab_enabled:
            # Lazy import keeps lightkurve/astropy/scipy/sklearn out of memory when disabled.
            from backend.app.services.fp_diagnostics_v2 import FPDiagnosticsServiceV2
            from backend.app.services.lightcurve_service_v2 import LightCurveServiceV2

            lc_v2 = LightCurveServiceV2(max_cache_items=12)
            application.state.lightcurve_service_v2 = lc_v2
            application.state.fp_diagnostics_service_v2 = FPDiagnosticsServiceV2(lc_v2)
        else:
            application.state.lightcurve_service_v2 = None
            application.state.fp_diagnostics_service_v2 = None

        application.state.xai_service_v2 = XAIServiceV2(
            max_cached_models=2 if constrained_mode else 8
        )
        application.state.uncertainty_service_v2 = UncertaintyServiceV2(
            max_cached_groups=1 if constrained_mode else None
        )
        application.state.report_service_v2 = ReportServiceV2(
            catalog_service=catalog_v2,
            comparison_service=application.state.comparison_service_v2,
            quality_service=application.state.quality_monitor_service_v2,
            xai_service=application.state.xai_service_v2,
            uncertainty_service=application.state.uncertainty_service_v2,
        )
        yield

    application = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        description=(
            "Backend inference and read-only research API for **ExoSight** — "
            "an independent scientific AI platform for NASA Kepler transit screening "
            "and deep-learning evaluation.\n\n"
            f"> **Scientific Screening Disclaimer:** {SCREENING_DISCLAIMER}"
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Registered innermost (LIFO) so HTTP 413/400 responses from body limiting
    # flow outward through CORSMiddleware and SecurityHeadersMiddleware.
    application.add_middleware(
        RequestBodyLimitMiddleware,
        path_limits={
            "/predict": MAX_PREDICTION_BODY_BYTES,
            "/api/v2/explain": MAX_EXPLAIN_BODY_BYTES,
            "/api/v2/uncertainty": MAX_UNCERTAINTY_BODY_BYTES,
        },
    )
    # Added outside RequestBodyLimitMiddleware and inside RateLimitMiddleware
    # (LIFO) so over-quota clients still receive 429 first, while busy 503
    # responses avoid body buffering and retain CORS + security headers.
    application.add_middleware(
        ConcurrencyLimitMiddleware,
        max_concurrent=get_max_concurrent_expensive(),
    )
    # Added immediately outside ConcurrencyLimitMiddleware (and inside CORS /
    # SecurityHeadersMiddleware via LIFO) so rate-limited requests are rejected
    # before touching the concurrency gate or streaming bodies.
    application.add_middleware(
        RateLimitMiddleware,
        general_limit=RATE_LIMIT_GENERAL_PER_MIN,
        predict_limit=RATE_LIMIT_PREDICT_PER_MIN,
        expensive_limit=RATE_LIMIT_EXPENSIVE_PER_MIN,
        window_seconds=RATE_LIMIT_WINDOW_SECONDS,
        max_keys=MAX_RATE_LIMIT_KEYS,
        trust_proxy_headers=is_proxy_headers_trusted(),
        trusted_proxy_hops=get_trusted_proxy_hops(),
    )
    cors_origins = get_cors_origins()
    trust_proxy_headers = is_proxy_headers_trusted()
    report_frame_ancestors = validate_frame_ancestors(cors_origins)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    # Added after CORSMiddleware so it wraps outermost: all responses—including
    # OPTIONS preflights and error responses—receive security headers without
    # altering Access-Control-* headers negotiated by CORSMiddleware.
    application.add_middleware(
        SecurityHeadersMiddleware,
        trust_proxy_headers=trust_proxy_headers,
        report_frame_ancestors=report_frame_ancestors,
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while serving %s %s", request.method, request.url.path)
        response = JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )
        apply_security_headers(
            response.headers,
            request.url.path,
            enable_hsts=resolve_is_https_request(
                request.scope,
                trust_proxy_headers=trust_proxy_headers,
            ),
            report_frame_ancestors=report_frame_ancestors,
        )
        return response

    application.include_router(health.router)
    application.include_router(model_info.router)
    application.include_router(prediction.router)
    application.include_router(explorer_v2.router)
    application.include_router(comparison_v2.router)
    application.include_router(quality_v2.router)
    if lab_enabled:
        from backend.app.routes import diagnostics_v2, transit_lab_v2

        application.include_router(transit_lab_v2.router)
        application.include_router(diagnostics_v2.router)
    else:
        transit_stub, diag_stub = _build_disabled_lab_routers()
        application.include_router(transit_stub)
        application.include_router(diag_stub)
    application.include_router(explain_v2.router)
    application.include_router(uncertainty_v2.router)
    application.include_router(reports_v2.router)
    return application


app = create_app()
