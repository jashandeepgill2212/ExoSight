"""Validation and PyTorch inference service for transit window predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from backend.app.config import (
    CLASS_LABELS,
    EXPECTED_IN_CHANNELS,
    EXPECTED_SEQ_LENGTH,
    MAX_BATCH_SIZE,
    SCREENING_DISCLAIMER,
)
from backend.app.services.model_service import ModelService


class InvalidPredictionInputError(ValueError):
    """Raised when prediction request payload violates shape or numerical rules."""


def _validate_and_stack_windows(
    window: list[list[float]] | None,
    windows: list[list[list[float]]] | None,
    expected_channels: int = EXPECTED_IN_CHANNELS,
    expected_length: int = EXPECTED_SEQ_LENGTH,
) -> tuple[np.ndarray, str]:
    """Validate single or batch transit windows and return (float32 array, input_mode)."""
    if window is not None and windows is not None:
        raise InvalidPredictionInputError(
            "Provide either 'window' (single) or 'windows' (batch), not both."
        )
    if window is None and windows is None:
        raise InvalidPredictionInputError(
            "Request must include either 'window' (single) or 'windows' (batch)."
        )

    if window is not None:
        raw_batch = [window]
        input_mode = "single"
    else:
        assert windows is not None
        raw_batch = windows
        input_mode = "batch"

    batch_size = len(raw_batch)
    if batch_size == 0:
        raise InvalidPredictionInputError("Batch 'windows' must contain at least 1 window.")
    if batch_size > MAX_BATCH_SIZE:
        raise InvalidPredictionInputError(
            f"Batch size {batch_size} exceeds maximum allowed size of {MAX_BATCH_SIZE}."
        )

    validated: list[np.ndarray] = []
    for idx, item in enumerate(raw_batch):
        if not isinstance(item, list) or len(item) != expected_channels:
            actual_ch = len(item) if isinstance(item, list) else type(item).__name__
            raise InvalidPredictionInputError(
                f"Window {idx} must have exactly {expected_channels} channels (got {actual_ch})."
            )
        ch_arrays: list[np.ndarray] = []
        for ch_idx, channel in enumerate(item):
            if not isinstance(channel, list) or len(channel) != expected_length:
                actual_len = len(channel) if isinstance(channel, list) else type(channel).__name__
                raise InvalidPredictionInputError(
                    f"Window {idx}, channel {ch_idx} must contain exactly "
                    f"{expected_length} numeric values (got {actual_len})."
                )
            try:
                arr = np.asarray(channel, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise InvalidPredictionInputError(
                    f"Window {idx}, channel {ch_idx} contains non-numeric values."
                ) from exc
            if arr.ndim != 1 or arr.shape[0] != expected_length:
                raise InvalidPredictionInputError(
                    f"Window {idx}, channel {ch_idx} has invalid shape {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise InvalidPredictionInputError(
                    f"Window {idx}, channel {ch_idx} contains NaN or infinite values."
                )
            ch_arrays.append(arr)
        validated.append(np.stack(ch_arrays, axis=0))

    tensor_np = np.stack(validated, axis=0).astype(np.float32)
    if not np.all(np.isfinite(tensor_np)):
        raise InvalidPredictionInputError(
            "Input contains values that overflow or become non-finite in float32."
        )
    return tensor_np, input_mode


def run_prediction(
    model_service: ModelService,
    window: list[list[float]] | None = None,
    windows: list[list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Validate inputs and execute CPU inference using torch.inference_mode()."""
    model = model_service.get_model_or_raise()
    batch_np, input_mode = _validate_and_stack_windows(
        window=window,
        windows=windows,
        expected_channels=model_service.in_channels,
        expected_length=model_service.seq_length,
    )

    threshold = model_service.threshold
    with torch.inference_mode():
        x_tensor = torch.from_numpy(batch_np).to(model_service.device)
        logits = model(x_tensor)
        probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)

    predictions: list[dict[str, Any]] = []
    for idx, p_pos_raw in enumerate(probs):
        p_pos = float(np.clip(p_pos_raw, 0.0, 1.0))
        p_neg = float(1.0 - p_pos)
        pred_label = 1 if p_pos >= threshold else 0
        predictions.append(
            {
                "index": idx,
                "predicted_class": CLASS_LABELS[pred_label],
                "predicted_label": pred_label,
                "probability_positive": p_pos,
                "probability_negative": p_neg,
            }
        )

    return {
        "model_name": model_service.MODEL_NAME,
        "device": str(model_service.device),
        "threshold": threshold,
        "batch_size": len(predictions),
        "input_mode": input_mode,
        "predictions": predictions,
        "disclaimer": SCREENING_DISCLAIMER,
    }
