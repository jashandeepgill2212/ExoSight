"""ExoSight V2 — Explainable AI routes (read-only frozen checkpoints)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from backend.app.services.prediction_service import InvalidPredictionInputError
from backend.app.services.xai_service_v2 import CheckpointUnavailableError, XAIServiceV2

router = APIRouter(prefix="/api/v2/explain", tags=["V2 Explainable AI"])


class ExplainRequest(BaseModel):
    window: list[list[float]] = Field(..., description="Preprocessed transit window with shape (2, 101).")
    model_group: str = Field(default="default_policyB")
    seed: int = Field(default=42)
    method: str = Field(default="all")
    ig_steps: int = Field(default=128, ge=8, le=256)
    occlusion_width: int = Field(default=5, ge=1, le=25)


@router.post(
    "",
    summary="Compute native PyTorch IG, Input x Gradient, and Occlusion attributions",
)
def explain_window(payload: ExplainRequest, request: Request) -> dict[str, Any]:
    svc: XAIServiceV2 = request.app.state.xai_service_v2
    try:
        return svc.explain(
            window=payload.window,
            model_group=payload.model_group,
            seed=payload.seed,
            method=payload.method,
            ig_steps=payload.ig_steps,
            occlusion_width=payload.occlusion_width,
        )
    except InvalidPredictionInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except CheckpointUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
