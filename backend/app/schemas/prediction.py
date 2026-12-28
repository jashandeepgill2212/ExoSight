"""Pydantic request schemas for exoplanet transit window prediction."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.app.config import EXPECTED_IN_CHANNELS, EXPECTED_SEQ_LENGTH, MAX_BATCH_SIZE

_EXAMPLE_CH0 = [0.0] * EXPECTED_SEQ_LENGTH
_EXAMPLE_CH1 = [0.0] * EXPECTED_SEQ_LENGTH


class PredictionRequest(BaseModel):
    """Accept either a single transit window or a batch of windows.

    Provide exactly one of:
    - ``window``: a single ``(2, 101)`` numeric matrix.
    - ``windows``: a batch of ``(2, 101)`` numeric matrices (1 to 256 items).

    Channel order (matching Phase 4 preprocessing):
    - Channel 0: ``ch0_shape_normalized_flux`` (baseline ~0, dip toward -1)
    - Channel 1: ``ch1_signed_log_relative_flux`` (preserves depth order-of-magnitude)
    """

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "summary": "Single transit window (2 x 101)",
                    "window": [_EXAMPLE_CH0, _EXAMPLE_CH1],
                },
                {
                    "summary": "Batch of two transit windows",
                    "windows": [
                        [_EXAMPLE_CH0, _EXAMPLE_CH1],
                        [_EXAMPLE_CH0, _EXAMPLE_CH1],
                    ],
                },
            ]
        }
    )

    window: Optional[list[list[float]]] = Field(
        default=None,
        description=(
            f"Single preprocessed transit window with shape "
            f"({EXPECTED_IN_CHANNELS}, {EXPECTED_SEQ_LENGTH})."
        ),
    )
    windows: Optional[list[list[list[float]]]] = Field(
        default=None,
        description=(
            f"Batch of preprocessed transit windows, each with shape "
            f"({EXPECTED_IN_CHANNELS}, {EXPECTED_SEQ_LENGTH}). "
            f"Maximum batch size: {MAX_BATCH_SIZE}."
        ),
    )
