"""ExoSight V2 — NASA Candidate Explorer routes (read-only)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.app.services.catalog_service_v2 import (
    ALLOWED_ACQ_FILTERS,
    ALLOWED_DISPOSITIONS,
    ALLOWED_SORT_FIELDS,
    ALLOWED_TRACK_FILTERS,
    KOI_ID_PATTERN,
    CatalogServiceV2,
    CatalogUnavailableError,
)

router = APIRouter(prefix="/api/v2/explorer", tags=["V2 Candidate Explorer"])


@router.get(
    "",
    summary="Search, filter, sort, and paginate frozen NASA KOI candidates",
)
def list_candidates(
    request: Request,
    q: Optional[str] = Query(default=None, max_length=64, description="Substring match on KIC ID or KOI ID."),
    disposition: Optional[str] = Query(default=None, description="CONFIRMED, CANDIDATE, or FALSE POSITIVE."),
    track: Optional[str] = Query(default=None, description="Track A, Track B, Track B Backup, or Unacquired."),
    acquisition_status: Optional[str] = Query(default=None),
    period_min: Optional[float] = Query(default=None, ge=0.0),
    period_max: Optional[float] = Query(default=None, ge=0.0),
    depth_min: Optional[float] = Query(default=None, ge=0.0),
    depth_max: Optional[float] = Query(default=None, ge=0.0),
    duration_min: Optional[float] = Query(default=None, ge=0.0),
    duration_max: Optional[float] = Query(default=None, ge=0.0),
    sort_by: str = Query(default="kepid"),
    sort_dir: str = Query(default="asc", pattern="^(asc|desc)$"),
    page: int = Query(default=1, ge=1, le=10000),
    page_size: int = Query(default=25, ge=1, le=100),
) -> dict[str, Any]:
    if disposition is not None and disposition.strip().upper() not in ALLOWED_DISPOSITIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid disposition filter. Allowed: {sorted(ALLOWED_DISPOSITIONS)}.",
        )
    if track is not None and track.strip() not in ALLOWED_TRACK_FILTERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid track filter. Allowed: {sorted(ALLOWED_TRACK_FILTERS)}.",
        )
    if acquisition_status is not None and acquisition_status.strip() not in ALLOWED_ACQ_FILTERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid acquisition_status filter. Allowed: {sorted(ALLOWED_ACQ_FILTERS)}.",
        )
    if sort_by not in ALLOWED_SORT_FIELDS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid sort_by field. Allowed: {sorted(ALLOWED_SORT_FIELDS)}.",
        )
    if period_min is not None and period_max is not None and period_min > period_max:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="period_min cannot exceed period_max.")
    if depth_min is not None and depth_max is not None and depth_min > depth_max:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="depth_min cannot exceed depth_max.")
    if duration_min is not None and duration_max is not None and duration_min > duration_max:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="duration_min cannot exceed duration_max.")

    service: CatalogServiceV2 = request.app.state.catalog_service_v2
    try:
        return service.query_candidates(
            q=q,
            disposition=disposition,
            track=track,
            acquisition_status=acquisition_status,
            period_min=period_min,
            period_max=period_max,
            depth_min=depth_min,
            depth_max=depth_max,
            duration_min=duration_min,
            duration_max=duration_max,
            sort_by=sort_by,
            sort_dir=sort_dir,
            page=page,
            page_size=page_size,
        )
    except CatalogUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get(
    "/{koi_id}",
    summary="Fetch details and host-star siblings for one KOI identifier",
)
def get_candidate_detail(koi_id: str, request: Request) -> dict[str, Any]:
    cleaned = koi_id.strip()
    if not KOI_ID_PATTERN.match(cleaned):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid KOI identifier format.")

    service: CatalogServiceV2 = request.app.state.catalog_service_v2
    try:
        result = service.get_candidate(cleaned)
    except CatalogUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"KOI '{cleaned}' not found in frozen catalogue.")
    return result
