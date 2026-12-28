"""ExoSight V2 — Data Quality Monitor routes (read-only)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.services.quality_monitor_v2 import (
    QualityArtifactError,
    QualityMonitorServiceV2,
)

router = APIRouter(prefix="/api/v2/data-quality", tags=["V2 Data Quality Monitor"])


@router.get(
    "",
    summary="Retrieve cached acquisition, conservation, attrition, and verification summary",
)
def get_data_quality(request: Request) -> dict[str, Any]:
    service: QualityMonitorServiceV2 = request.app.state.quality_monitor_service_v2
    try:
        return service.get_quality_payload()
    except QualityArtifactError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
