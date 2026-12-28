"""Health check route."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.app.config import API_VERSION
from backend.app.schemas.responses import HealthResponse
from backend.app.services.model_service import ModelService

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="API and model readiness check",
    description=(
        "Reports whether the API is running and whether the trained ExoplanetCNN1D "
        "checkpoint loaded successfully. Never reports model_loaded=true when "
        "checkpoint loading failed."
    ),
)
def health_check(request: Request) -> HealthResponse:
    service: ModelService = request.app.state.model_service
    payload = service.get_health_payload()
    return HealthResponse(api_version=API_VERSION, **payload)
