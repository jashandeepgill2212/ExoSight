"""Model metadata route."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.schemas.responses import ErrorResponse, ModelInfoResponse
from backend.app.services.model_service import ModelService

router = APIRouter(prefix="/model", tags=["Model Information"])


@router.get(
    "/info",
    response_model=ModelInfoResponse,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Retrieve loaded model architecture and pilot evaluation summary",
    description=(
        "Returns metadata for the experimental ExoplanetCNN1D screening model, "
        "including input shape, parameter counts, dataset summary, and actual "
        "Phase 5 evaluation metrics."
    ),
)
def get_model_info(request: Request) -> ModelInfoResponse:
    service: ModelService = request.app.state.model_service
    if not service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=service.load_error or "Trained model checkpoint is unavailable.",
        )
    return ModelInfoResponse(**service.get_model_info_payload())
