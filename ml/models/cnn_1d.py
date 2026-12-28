"""PyTorch 1D Convolutional Neural Network for exoplanet transit screening.

Input shape : (batch_size, in_channels=2, seq_length=101)
  - Channel 0: local shape-normalized relative flux (baseline 0, dip toward -1)
  - Channel 1: signed log relative flux (preserves depth order-of-magnitude)

Architecture:
  Conv1d(2 -> 32, k=5, pad=2) -> ReLU -> MaxPool1d(2)
  Conv1d(32 -> 64, k=5, pad=2) -> ReLU -> MaxPool1d(2)
  Conv1d(64 -> 128, k=3, pad=1) -> ReLU
  AdaptiveAvgPool1d(1) -> Flatten
  Linear(128 -> 64) -> ReLU -> Dropout(0.3) -> Linear(64 -> 1)

Returns raw logits during training (use BCEWithLogitsLoss for numerical stability).
Call predict_proba() for sigmoid screening scores in [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ExoplanetCNN1D(nn.Module):
    """1D CNN binary classifier producing a single transit-signal logit."""

    def __init__(
        self,
        in_channels: int = 2,
        seq_length: int = 101,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.seq_length = int(seq_length)
        self.dropout_rate = float(dropout)

        self.features = nn.Sequential(
            # Block 1: (B, 2, 101) -> (B, 32, 50)
            nn.Conv1d(self.in_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            # Block 2: (B, 32, 50) -> (B, 64, 25)
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            # Block 3: (B, 64, 25) -> (B, 128, 25)
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch_size, 1)."""
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, C, L), got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        feat = self.features(x)
        pooled = self.global_pool(feat)
        logits = self.classifier(pooled)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid screening probabilities of shape (batch_size, 1)."""
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
