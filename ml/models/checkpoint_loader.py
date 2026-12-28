"""Lightweight pure-PyTorch checkpoint loader for ExoplanetCNN1D.

Avoids importing Matplotlib, scikit-learn, SciPy, Pandas, Astropy, or
Lightkurve during runtime inference. Preserves exact checkpoint loading
semantics with ``ml.evaluation.evaluate_cnn.load_trained_cnn``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ml.models.cnn_1d import ExoplanetCNN1D

REQUIRED_CHECKPOINT_KEYS = (
    "in_channels",
    "seq_length",
    "dropout",
    "model_state_dict",
)


def load_trained_cnn(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[ExoplanetCNN1D, dict[str, Any]]:
    """Load an existing frozen ExoplanetCNN1D checkpoint strictly on ``device``.

    Uses ``weights_only=True`` and validates required metadata keys before
    instantiating the exact ``ExoplanetCNN1D`` architecture.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Checkpoint '{checkpoint_path.name}' must be a mapping.")
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in ckpt]
    if missing:
        raise ValueError(
            f"Checkpoint '{checkpoint_path.name}' is missing required keys: {missing}."
        )
    model = ExoplanetCNN1D(
        in_channels=int(ckpt["in_channels"]),
        seq_length=int(ckpt["seq_length"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt
