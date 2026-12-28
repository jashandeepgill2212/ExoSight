"""ExoSight V2 — Transit Analysis Laboratory routes (read-only)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.app.services.lightcurve_service_v2 import (
    InvalidLabParameterError,
    LightCurveArtifactError,
    LightCurveServiceV2,
    TargetNotFoundError,
)

router = APIRouter(prefix="/api/v2/transit-lab", tags=["V2 Transit Analysis Laboratory"])


@router.get(
    "/targets",
    summary="List locally available Track A and Track B light-curve targets",
)
def list_lab_targets(
    request: Request,
    q: Optional[str] = Query(default=None, max_length=64),
    track: Optional[str] = Query(default=None),
    disposition: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=400),
) -> dict[str, Any]:
    svc: LightCurveServiceV2 = request.app.state.lightcurve_service_v2
    try:
        return svc.list_targets(q=q, track=track, disposition=disposition, limit=limit)
    except InvalidLabParameterError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get(
    "/{koi_id}/lightcurve",
    summary="Retrieve raw, cleaned, normalized, phase-folded, and transit-centered light-curve data",
)
def get_target_lightcurve(
    koi_id: str,
    request: Request,
    track: Optional[str] = Query(default=None),
    policy: str = Query(default="default_policyB"),
    quarter: Optional[int] = Query(default=None, ge=0, le=17),
    epoch_index: Optional[int] = Query(default=None),
    time_min_bkjd: Optional[float] = Query(default=None),
    time_max_bkjd: Optional[float] = Query(default=None),
    max_points: int = Query(default=1200, ge=100, le=4000),
) -> dict[str, Any]:
    svc: LightCurveServiceV2 = request.app.state.lightcurve_service_v2
    try:
        return svc.build_lightcurve_response(
            identifier=koi_id,
            track=track,
            policy=policy,
            quarter=quarter,
            epoch_index=epoch_index,
            time_min_bkjd=time_min_bkjd,
            time_max_bkjd=time_max_bkjd,
            max_points=max_points,
        )
    except InvalidLabParameterError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except TargetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except LightCurveArtifactError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
