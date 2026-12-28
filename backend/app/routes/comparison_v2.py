"""ExoSight V2 — Model Comparison Laboratory routes (read-only)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.services.comparison_service_v2 import (
    ComparisonArtifactError,
    ComparisonServiceV2,
)

router = APIRouter(prefix="/api/v2/comparison", tags=["V2 Model Comparison Laboratory"])


@router.get(
    "",
    summary="Retrieve verified Track A and Track B model comparison metrics",
)
def get_model_comparison(request: Request) -> dict[str, Any]:
    service: ComparisonServiceV2 = request.app.state.comparison_service_v2
    try:
        return service.get_comparison_payload()
    except ComparisonArtifactError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
