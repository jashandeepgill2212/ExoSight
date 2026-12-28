"""ExoSight V2 — Heuristic False-Positive Diagnostic routes (read-only)."""

from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.app.services.fp_diagnostics_v2 import FPDiagnosticsServiceV2
from backend.app.services.lightcurve_service_v2 import (
    InvalidLabParameterError,
    LightCurveArtifactError,
    TargetNotFoundError,
)

router = APIRouter(prefix="/api/v2/diagnostics", tags=["V2 False-Positive Diagnostics"])


@router.get(
    "/{koi_id}",
    summary="Compute heuristic astrophysical screening indicators for a local target",
)
def get_target_diagnostics(
    koi_id: str,
    request: Request,
    track: Optional[str] = Query(default=None),
    policy: str = Query(default="default_policyB"),
) -> dict[str, Any]:
    svc: FPDiagnosticsServiceV2 = request.app.state.fp_diagnostics_service_v2
    try:
        return svc.run_diagnostics(identifier=koi_id, track=track, policy=policy)
    except InvalidLabParameterError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except TargetNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except LightCurveArtifactError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
