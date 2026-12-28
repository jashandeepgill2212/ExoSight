"""Prediction route for single or batch preprocessed transit windows."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from backend.app.schemas.prediction import PredictionRequest
from backend.app.schemas.responses import ErrorResponse, PredictionResponse
from backend.app.services.model_service import ModelService, ModelUnavailableError
from backend.app.services.prediction_service import (
    InvalidPredictionInputError,
    run_prediction,
)

router = APIRouter(tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
        status.HTTP_500_INTERNAL_SERVER_ERROR: {"model": ErrorResponse},
    },
    summary="Score single or batch Kepler transit windows",
    description=(
        "Accepts either a single `(2, 101)` transit window (`window`) or a batch "
        "of `(2, 101)` transit windows (`windows`). Validates exact dimensions, "
        "numeric values, and finiteness (no NaN/Infinity). "
        "Returns automated screening scores — NOT scientific confirmation of an exoplanet."
    ),
)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    service: ModelService = request.app.state.model_service
    try:
        result = run_prediction(
            model_service=service,
            window=payload.window,
            windows=payload.windows,
        )
    except InvalidPredictionInputError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return PredictionResponse(**result)
