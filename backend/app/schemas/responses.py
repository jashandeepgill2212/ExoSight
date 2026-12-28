"""Pydantic response schemas for health, model info, and predictions."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service and model readiness status."""

    status: str = Field(..., description="API health status: 'ok' or 'degraded'.")
    api_version: str = Field(..., description="Backend API version.")
    model_loaded: bool = Field(..., description="True only when the trained checkpoint is loaded and ready.")
    model_name: str = Field(..., description="Model architecture name.")
    device: str = Field(..., description="Inference compute device (e.g., 'cpu').")
    checkpoint_name: Optional[str] = Field(default=None, description="Loaded checkpoint filename.")
    best_epoch: Optional[int] = Field(default=None, description="Training epoch of the loaded checkpoint.")
    error: Optional[str] = Field(default=None, description="Public summary if the model is unavailable.")


class ModelInfoResponse(BaseModel):
    """Metadata describing the loaded experimental screening model."""

    model_name: str
    checkpoint_available: bool
    checkpoint_name: str
    best_epoch: Optional[int] = None
    architecture_summary: list[str]
    input_shape: list[int] = Field(..., description="Expected per-sample shape [channels, length].")
    supported_channels: list[str]
    parameter_count: int
    trainable_parameter_count: int = Field(
        ..., description="Trainable parameters in current serving state (0 when frozen for inference)."
    )
    class_mapping: dict[str, str]
    classification_threshold: float
    training_device: str
    inference_device: str
    training_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="Summary of the authentic Phase 4/5 pilot dataset and training run.",
    )
    evaluation_summary: Optional[dict[str, Any]] = Field(
        default=None,
        description="Actual Phase 5 held-out test metrics loaded from evaluation_report.json.",
    )
    experimental_notice: str
    disclaimer: str


class SingleWindowPrediction(BaseModel):
    """Prediction output for one transit window."""

    index: int = Field(..., description="Zero-based index matching input request order.")
    predicted_class: str = Field(..., description="'CONFIRMED' (potential transit) or 'FALSE POSITIVE'.")
    predicted_label: int = Field(..., description="Binary class label (1 = CONFIRMED, 0 = FALSE POSITIVE).")
    probability_positive: float = Field(
        ..., ge=0.0, le=1.0, description="Sigmoid probability for class 1 (CONFIRMED-like transit)."
    )
    probability_negative: float = Field(
        ..., ge=0.0, le=1.0, description="Probability for class 0 (FALSE POSITIVE-like signal)."
    )


class PredictionResponse(BaseModel):
    """Response payload for POST /predict."""

    model_name: str
    device: str
    threshold: float = Field(..., ge=0.0, le=1.0)
    batch_size: int = Field(..., ge=1)
    input_mode: str = Field(..., description="'single' or 'batch'.")
    predictions: list[SingleWindowPrediction]
    disclaimer: str


class ErrorResponse(BaseModel):
    """Safe public error payload without local paths or stack traces."""

    detail: str
