"""Train the PyTorch 1D CNN on Phase 4 preprocessed Kepler transit windows.

Strict data discipline:
- Trains ONLY on X_train.npy / y_train.npy.
- Uses X_val.npy / y_val.npy strictly for early stopping, LR scheduling, and best
  checkpoint selection.
- NEVER loads or touches X_test.npy / y_test.npy during training.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.cnn_1d import ExoplanetCNN1D, count_parameters  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "ml" / "checkpoints"
PLOTS_DIR = PROJECT_ROOT / "docs" / "model_training"


class LightCurveDataset(Dataset):
    """Simple PyTorch Dataset wrapping preprocessed float32 windows and int64 labels."""

    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.float32)).unsqueeze(1)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    preds = (probs >= threshold).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    threshold: float = 0.5,
) -> tuple[float, dict[str, float]]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered: {loss.item()}")

            if is_train:
                loss.backward()
                optimizer.step()

            bs = int(xb.size(0))
            total_loss += float(loss.item()) * bs
            total_samples += bs

            probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
            all_probs.append(probs)
            all_targets.append(yb.detach().cpu().numpy().reshape(-1).astype(np.int64))

    avg_loss = total_loss / max(total_samples, 1)
    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    return float(avg_loss), metrics


def plot_training_curves(history: list[dict[str, Any]], best_epoch: int, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "axes.titlecolor": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#e2e8f0",
            "grid.color": "#1e293b",
            "grid.linewidth": 0.7,
            "legend.facecolor": "#0f172a",
            "legend.edgecolor": "#334155",
        }
    )

    epochs = [h["epoch"] for h in history]
    saved: list[Path] = []

    def _save_single(train_key: str, val_key: str, title: str, ylabel: str, filename: str) -> None:
        fig, ax = plt.subplots(figsize=(9, 4.9), dpi=160)
        ax.plot(epochs, [h[train_key] for h in history], color="#38bdf8", lw=2.0, label="Train")
        ax.plot(epochs, [h[val_key] for h in history], color="#22c55e", lw=2.0, label="Validation")
        ax.axvline(best_epoch, color="#f59e0b", linestyle="--", lw=1.3, label=f"Best epoch ({best_epoch})")
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout()
        p = output_dir / filename
        fig.savefig(p, facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(p)

    _save_single("train_loss", "val_loss", "1D CNN Training vs. Validation Loss (BCEWithLogitsLoss)", "Binary Cross-Entropy Loss", "loss_curve.png")
    _save_single("train_accuracy", "val_accuracy", "1D CNN Training vs. Validation Accuracy", "Accuracy", "accuracy_curve.png")
    _save_single("train_f1", "val_f1", "1D CNN Training vs. Validation F1-Score", "F1-Score", "f1_curve.png")

    # Combined 3-panel overview
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=160)
    panels = [
        ("train_loss", "val_loss", "Loss (BCE)", "Loss"),
        ("train_accuracy", "val_accuracy", "Accuracy", "Accuracy"),
        ("train_f1", "val_f1", "F1-Score", "F1-Score"),
    ]
    for ax, (tk, vk, ptitle, ylabel) in zip(axes, panels):
        ax.plot(epochs, [h[tk] for h in history], color="#38bdf8", lw=1.9, label="Train")
        ax.plot(epochs, [h[vk] for h in history], color="#22c55e", lw=1.9, label="Validation")
        ax.axvline(best_epoch, color="#f59e0b", linestyle="--", lw=1.2, label=f"Best ({best_epoch})")
        ax.set_title(ptitle, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.6)
    fig.suptitle(
        "PyTorch 1D CNN Training History — Pilot Kepler Dataset (Model Selected on Val Loss)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    overview_path = output_dir / "training_overview.png"
    fig.savefig(overview_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(overview_path)
    return saved


def train_model(
    processed_dir: Path = PROCESSED_DIR,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    plots_dir: Path = PLOTS_DIR,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    lr_patience: int = 6,
    dropout: float = 0.3,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")

    # Sanity checks (strictly train + val only).
    assert X_train.ndim == 3 and X_val.ndim == 3
    assert X_train.shape[1:] == X_val.shape[1:]
    assert np.all(np.isfinite(X_train)) and np.all(np.isfinite(X_val))

    in_channels = int(X_train.shape[1])
    seq_length = int(X_train.shape[2])

    # Check training class balance ONLY from training labels (never val/test).
    pos_train = int((y_train == 1).sum())
    neg_train = int((y_train == 0).sum())
    pos_ratio = neg_train / max(pos_train, 1)
    # Apply pos_weight only when meaningful imbalance exists (>1.5x or <0.67x).
    use_pos_weight = pos_ratio > 1.5 or pos_ratio < (1.0 / 1.5)
    pos_weight_val = float(pos_ratio) if use_pos_weight else 1.0

    train_ds = LightCurveDataset(X_train, y_train)
    val_ds = LightCurveDataset(X_val, y_val)

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ExoplanetCNN1D(
        in_channels=in_channels,
        seq_length=seq_length,
        dropout=dropout,
    ).to(device)
    param_counts = count_parameters(model)

    if use_pos_weight:
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
        )
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=lr_patience, min_lr=1e-6
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = checkpoint_dir / "best_cnn_model.pt"

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_train_metrics: dict[str, float] = {}
    best_train_loss = float("inf")
    epochs_without_improve = 0

    print("=" * 72)
    print("PYTORCH 1D CNN TRAINING (PILOT DATASET)")
    print("=" * 72)
    print(f"Device           : {device} (torch {torch.__version__})")
    print(f"Input shape      : ({in_channels}, {seq_length})")
    print(f"Parameters       : {param_counts['total']:,} (trainable: {param_counts['trainable']:,})")
    print(f"Train samples    : {len(y_train)} (pos={pos_train}, neg={neg_train}, neg/pos={pos_ratio:.3f})")
    print(f"Val samples      : {len(y_val)} (pos={int((y_val==1).sum())}, neg={int((y_val==0).sum())})")
    print(f"pos_weight used  : {use_pos_weight} (value={pos_weight_val:.3f})")
    print(f"Hyperparameters  : lr={lr}, wd={weight_decay}, batch={batch_size}, max_ep={epochs}, patience={patience}")
    print("-" * 72)

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_m = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, threshold=threshold
        )
        val_loss, val_m = run_epoch(
            model, val_loader, criterion, device, optimizer=None, threshold=threshold
        )
        scheduler.step(val_loss)

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_m["accuracy"], 6),
            "train_precision": round(train_m["precision"], 6),
            "train_recall": round(train_m["recall"], 6),
            "train_f1": round(train_m["f1"], 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_m["accuracy"], 6),
            "val_precision": round(val_m["precision"], 6),
            "val_recall": round(val_m["recall"], 6),
            "val_f1": round(val_m["f1"], 6),
        }
        history.append(record)

        improved = val_loss < (best_val_loss - 1e-6)
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_val_metrics = val_m
            best_train_metrics = train_m
            best_train_loss = train_loss
            epochs_without_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": float(val_loss),
                    "val_metrics": val_m,
                    "train_loss": float(train_loss),
                    "train_metrics": train_m,
                    "in_channels": in_channels,
                    "seq_length": seq_length,
                    "dropout": dropout,
                },
                best_ckpt_path,
            )
            marker = " *BEST*"
        else:
            epochs_without_improve += 1
            marker = ""

        if epoch == 1 or epoch % 5 == 0 or improved:
            print(
                f"Epoch {epoch:>3}/{epochs} | lr={current_lr:.1e} | "
                f"tr_loss={train_loss:.4f} acc={train_m['accuracy']:.3f} f1={train_m['f1']:.3f} | "
                f"va_loss={val_loss:.4f} acc={val_m['accuracy']:.3f} f1={val_m['f1']:.3f}{marker}"
            )

        if epochs_without_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (no val_loss improvement for {patience} epochs).")
            break

    elapsed_s = time.perf_counter() - t_start
    plot_paths = plot_training_curves(history, best_epoch, plots_dir)

    model_config = {
        "architecture": "ExoplanetCNN1D",
        "layers": [
            "Conv1d(2->32, k=5, pad=2) + ReLU + MaxPool1d(2)",
            "Conv1d(32->64, k=5, pad=2) + ReLU + MaxPool1d(2)",
            "Conv1d(64->128, k=3, pad=1) + ReLU",
            "AdaptiveAvgPool1d(1) + Flatten",
            f"Linear(128->64) + ReLU + Dropout({dropout}) + Linear(64->1)",
        ],
        "parameter_counts": param_counts,
        "in_channels": in_channels,
        "seq_length": seq_length,
        "channels": ["ch0_shape_normalized_flux", "ch1_signed_log_relative_flux"],
        "class_mapping": {"0": "FALSE POSITIVE", "1": "CONFIRMED"},
        "classification_threshold": threshold,
        "dropout": dropout,
        "training": {
            "optimizer": "Adam",
            "loss": "BCEWithLogitsLoss",
            "pos_weight_used": use_pos_weight,
            "pos_weight_value": round(pos_weight_val, 4),
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": epochs,
            "epochs_completed": len(history),
            "early_stopping_patience": patience,
            "lr_scheduler": f"ReduceLROnPlateau(factor=0.5, patience={lr_patience}, min_lr=1e-6)",
            "random_seed": seed,
            "device": str(device),
            "training_duration_seconds": round(elapsed_s, 2),
        },
        "best_checkpoint": {
            "path": str(best_ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "best_epoch": best_epoch,
            "train_loss": round(best_train_loss, 6),
            "train_metrics": {k: round(v, 6) for k, v in best_train_metrics.items()},
            "val_loss": round(best_val_loss, 6),
            "val_metrics": {k: round(v, 6) for k, v in best_val_metrics.items()},
        },
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    (checkpoint_dir / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    (checkpoint_dir / "training_history.json").write_text(
        json.dumps({"best_epoch": best_epoch, "history": history}, indent=2),
        encoding="utf-8",
    )

    print("-" * 72)
    print(f"Training completed in {elapsed_s:.2f}s ({len(history)} epochs) on {device}")
    print(
        f"Best epoch : {best_epoch} | tr_loss={best_train_loss:.4f} | "
        f"va_loss={best_val_loss:.4f} | va_acc={best_val_metrics['accuracy']:.4f} | "
        f"va_f1={best_val_metrics['f1']:.4f}"
    )
    print(f"Checkpoint : {best_ckpt_path}")
    print(f"Plots      : {', '.join(p.name for p in plot_paths)}")
    print("=" * 72)
    return model_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch 1D CNN for exoplanet screening.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr-patience", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    a = parse_args()
    train_model(
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        weight_decay=a.weight_decay,
        patience=a.patience,
        lr_patience=a.lr_patience,
        dropout=a.dropout,
        seed=a.seed,
        threshold=a.threshold,
    )
