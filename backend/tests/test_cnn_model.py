"""Automated unit tests for the Phase 5 PyTorch 1D CNN model and checkpoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.cnn_1d import ExoplanetCNN1D, count_parameters  # noqa: E402
from ml.training.train_cnn import set_reproducible_seed  # noqa: E402

CHECKPOINT_PATH = PROJECT_ROOT / "ml" / "checkpoints" / "best_cnn_model.pt"
MODEL_CONFIG_PATH = PROJECT_ROOT / "ml" / "checkpoints" / "model_config.json"
EVAL_REPORT_PATH = PROJECT_ROOT / "ml" / "evaluation" / "evaluation_report.json"


def test_input_and_output_shapes() -> None:
    model = ExoplanetCNN1D(in_channels=2, seq_length=101, dropout=0.3)
    x = torch.randn(8, 2, 101)
    logits = model(x)
    assert logits.shape == (8, 1)


def test_wrong_input_shape_raises() -> None:
    model = ExoplanetCNN1D(in_channels=2, seq_length=101)
    with pytest.raises(ValueError):
        model(torch.randn(8, 101))  # missing channel dim
    with pytest.raises(ValueError):
        model(torch.randn(8, 1, 101))  # wrong channel count


def test_forward_backward_and_finite_loss() -> None:
    set_reproducible_seed(42)
    model = ExoplanetCNN1D(in_channels=2, seq_length=101, dropout=0.3)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(6, 2, 101)
    y = torch.tensor([[1.0], [0.0], [1.0], [0.0], [1.0], [0.0]])

    optimizer.zero_grad()
    logits = model(x)
    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()

    grads_nonzero = any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in model.parameters()
    )
    assert grads_nonzero
    optimizer.step()


def test_probability_range() -> None:
    model = ExoplanetCNN1D(in_channels=2, seq_length=101, dropout=0.3)
    x = torch.randn(16, 2, 101) * 3.0
    probs = model.predict_proba(x)
    assert probs.shape == (16, 1)
    assert torch.all(torch.isfinite(probs))
    assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_reproducibility() -> None:
    x = torch.randn(4, 2, 101)
    set_reproducible_seed(123)
    m1 = ExoplanetCNN1D(in_channels=2, seq_length=101, dropout=0.3).eval()
    with torch.no_grad():
        out1 = m1(x)

    set_reproducible_seed(123)
    m2 = ExoplanetCNN1D(in_channels=2, seq_length=101, dropout=0.3).eval()
    with torch.no_grad():
        out2 = m2(x)

    assert torch.allclose(out1, out2, atol=1e-7)


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    set_reproducible_seed(42)
    model = ExoplanetCNN1D(in_channels=2, seq_length=101, dropout=0.3).eval()
    x = torch.randn(5, 2, 101)
    with torch.no_grad():
        before = model.predict_proba(x)

    ckpt_file = tmp_path / "test_cnn.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt_file)

    reloaded = ExoplanetCNN1D(in_channels=2, seq_length=101, dropout=0.3).eval()
    state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    reloaded.load_state_dict(state["model_state_dict"])
    with torch.no_grad():
        after = reloaded.predict_proba(x)

    assert torch.allclose(before, after, atol=1e-7)


def test_saved_trained_checkpoint_cpu_inference() -> None:
    assert CHECKPOINT_PATH.is_file(), "best_cnn_model.pt not found"
    assert MODEL_CONFIG_PATH.is_file(), "model_config.json not found"
    assert EVAL_REPORT_PATH.is_file(), "evaluation_report.json not found"

    cfg = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model = ExoplanetCNN1D(
        in_channels=int(ckpt["in_channels"]),
        seq_length=int(ckpt["seq_length"]),
        dropout=float(ckpt["dropout"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x_sample = torch.from_numpy(
        np.load(PROJECT_ROOT / "data" / "processed" / "X_val.npy")[:4]
    )
    probs = model.predict_proba(x_sample)
    assert probs.shape == (4, 1)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))
    assert count_parameters(model)["total"] == cfg["parameter_counts"]["total"]
