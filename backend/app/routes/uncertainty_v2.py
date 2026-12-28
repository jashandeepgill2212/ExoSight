"""ExoSight V2 — 5-seed Prediction Uncertainty routes (read-only frozen checkpoints)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from backend.app.services.prediction_service import InvalidPredictionInputError
from backend.app.services.uncertainty_service_v2 import UncertaintyServiceV2
from backend.app.services.xai_service_v2 import CheckpointUnavailableError

router = APIRouter(prefix="/api/v2/uncertainty", tags=["V2 Prediction Uncertainty"])


class UncertaintyRequest(BaseModel):
    window: list[list[float]] = Field(..., description="Preprocessed transit window with shape (2, 101).")
    ensemble_group: str = Field(default="default_policyB")


@router.get(
    "/samples",
    summary="List diverse saved Track B test windows for live seed-42 verification",
)
def list_uncertainty_samples(
    request: Request,
    ensemble_group: str = Query(default="default_policyB"),
    limit: int = Query(default=16, ge=2, le=40),
) -> dict[str, Any]:
    svc: UncertaintyServiceV2 = request.app.state.uncertainty_service_v2
    try:
        return svc.list_sample_windows(ensemble_group=ensemble_group, limit=limit)
    except InvalidPredictionInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except CheckpointUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get(
    "/sample/{ensemble_group}/{test_index}",
    summary="Fetch one frozen Track B test window (2, 101) by index",
)
def get_uncertainty_sample(ensemble_group: str, test_index: int, request: Request) -> dict[str, Any]:
    svc: UncertaintyServiceV2 = request.app.state.uncertainty_service_v2
    try:
        return svc.get_sample_window(ensemble_group=ensemble_group, test_index=test_index)
    except InvalidPredictionInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except CheckpointUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post(
    "",
    summary="Run homogeneous 5-seed ensemble uncertainty & saved-prediction verification",
)
def predict_uncertainty(payload: UncertaintyRequest, request: Request) -> dict[str, Any]:
    svc: UncertaintyServiceV2 = request.app.state.uncertainty_service_v2
    try:
        return svc.predict_uncertainty(window=payload.window, ensemble_group=payload.ensemble_group)
    except InvalidPredictionInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except CheckpointUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
