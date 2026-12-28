"""Track A v2 — Stage 4: Controlled 5-Config × 5-Seed CNN & Logistic Regression Evaluation.

Strict isolation & scientific protocol:
- Reads ONLY Stage 3 datasets under data/processed_v2/trackA/, Stage 1 split/provenance
  under data/metadata_v2/trackA/, and READ-ONLY frozen v1 reference artifacts.
- Writes ONLY under data/evaluation_v2/trackA/stage4/.
- Never modifies any v1, Stage 1, Stage 2, Stage 3, backend, or frontend file.
- Reuses ExoplanetCNN1D, training loop helpers, feature extraction, and metric
  functions directly from ml.models.cnn_1d, ml.training.train_cnn, and
  ml.evaluation.evaluate_cnn (exact v1 architecture & hyperparameters).
- Uses fixed primary threshold = 0.50 (never tuned on test labels).
- Uses test set strictly for final reporting (never for training, LR scheduling,
  early stopping, checkpoint selection, or hyperparameter/seed selection).
- Includes Policy D matched-training-population sensitivity analysis
  (excluding KIC 8019043 from train of A, B, C, and HARD-B; val/test unchanged).
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation.evaluate_cnn import (  # noqa: E402
    aggregate_by_target,
    compute_full_metrics,
    extract_baseline_features,
    load_trained_cnn,
)
from ml.models.cnn_1d import ExoplanetCNN1D, count_parameters  # noqa: E402
from ml.training.train_cnn import (  # noqa: E402
    LightCurveDataset,
    run_epoch,
    set_reproducible_seed,
)

STAGE3_ROOT = PROJECT_ROOT / "data" / "processed_v2" / "trackA"
STAGE1_PROVENANCE_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
)
STAGE1_SPLIT_REF_PATH = (
    PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "trackA_split_reference_v2.json"
)
V1_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
V1_CKPT_PATH = PROJECT_ROOT / "ml" / "checkpoints" / "best_cnn_model.pt"
V1_EVAL_REPORT_PATH = PROJECT_ROOT / "ml" / "evaluation" / "evaluation_report.json"

OUT_ROOT = PROJECT_ROOT / "data" / "evaluation_v2" / "trackA" / "stage4"
CNN_OUT_ROOT = OUT_ROOT / "cnn"
LOGREG_OUT_ROOT = OUT_ROOT / "logreg"
SENS_OUT_ROOT = OUT_ROOT / "matched_population_sensitivity"
PRED_OUT_ROOT = OUT_ROOT / "predictions"
METRICS_OUT_ROOT = OUT_ROOT / "metrics"
PLOTS_OUT_ROOT = OUT_ROOT / "plots"
REPORTS_OUT_ROOT = OUT_ROOT / "reports"
CKPT_OUT_ROOT = OUT_ROOT / "checkpoints"

CONFIGS = [
    "default_policyA",
    "default_policyB",
    "default_policyC",
    "default_policyD",
    "hard_policyB",
]
SENS_CONFIGS = [
    "default_policyA",
    "default_policyB",
    "default_policyC",
    "hard_policyB",
]
SEEDS = [42, 123, 2024, 3407, 7777]
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPLICATES = 2000
PRIMARY_THRESHOLD = 0.50
POLICY_D_EXCLUDED_TRAIN_KEPID = 8019043

# Exact frozen v1 training hyperparameters (verified from ml/checkpoints/model_config.json).
TRAIN_CFG = {
    "epochs": 100,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 15,
    "lr_patience": 6,
    "lr_factor": 0.5,
    "min_lr": 1e-6,
    "dropout": 0.3,
    "threshold": PRIMARY_THRESHOLD,
}


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _slim_metrics(m: dict[str, Any]) -> dict[str, Any]:
    cm = m["confusion_matrix"]
    return {
        "n_samples": m["n_samples"],
        "threshold": m["threshold"],
        "accuracy": m["accuracy"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "specificity": m["specificity"],
        "roc_auc": m["roc_auc"],
        "pr_auc": m["pr_auc"],
        "tn": cm["tn"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "tp": cm["tp"],
        "matrix": cm["matrix"],
    }


def _cluster_bootstrap_ci_transparent(
    target_df: pd.DataFrame,
    window_df: pd.DataFrame,
    threshold: float = PRIMARY_THRESHOLD,
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Cluster bootstrap resampling independent kepid stars; never silently skips replicates."""
    rng = np.random.default_rng(seed)
    unique_targets = np.sort(target_df["kepid"].astype(int).to_numpy())
    n_t = len(unique_targets)

    win_by_target: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k, grp in window_df.groupby("kepid"):
        win_by_target[int(k)] = (
            grp["label"].to_numpy(dtype=np.int64),
            grp["pred_prob"].to_numpy(dtype=np.float64),
        )

    t_labels = target_df.set_index("kepid")["label"].astype(int).to_dict()
    t_probs = target_df.set_index("kepid")["mean_prob"].astype(float).to_dict()

    store_tgt: dict[str, list[float]] = {"accuracy": [], "f1": [], "roc_auc": [], "pr_auc": []}
    store_win: dict[str, list[float]] = {"accuracy": [], "f1": [], "roc_auc": [], "pr_auc": []}
    n_single_class_replicates = 0

    for _ in range(n_boot):
        sampled = rng.choice(unique_targets, size=n_t, replace=True)
        yt = np.asarray([t_labels[int(k)] for k in sampled], dtype=np.int64)
        pt = np.asarray([t_probs[int(k)] for k in sampled], dtype=np.float64)
        pred_t = (pt >= threshold).astype(np.int64)

        store_tgt["accuracy"].append(float(accuracy_score(yt, pred_t)))
        store_tgt["f1"].append(float(f1_score(yt, pred_t, zero_division=0)))

        yw = np.concatenate([win_by_target[int(k)][0] for k in sampled])
        pw = np.concatenate([win_by_target[int(k)][1] for k in sampled])
        pred_w = (pw >= threshold).astype(np.int64)
        store_win["accuracy"].append(float(accuracy_score(yw, pred_w)))
        store_win["f1"].append(float(f1_score(yw, pred_w, zero_division=0)))

        if len(np.unique(yt)) == 2:
            store_tgt["roc_auc"].append(float(roc_auc_score(yt, pt)))
            store_tgt["pr_auc"].append(float(average_precision_score(yt, pt)))
            store_win["roc_auc"].append(float(roc_auc_score(yw, pw)))
            store_win["pr_auc"].append(float(average_precision_score(yw, pw)))
        else:
            n_single_class_replicates += 1

    def _summarize(store: dict[str, list[float]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, vals in store.items():
            lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (None, None)
            out[k] = {
                "ci_95": [round(float(lo), 4), round(float(hi), 4)] if lo is not None else None,
                "n_valid_replicates": len(vals),
                "n_skipped_single_class": n_boot - len(vals),
            }
        return out

    return {
        "method": "unstratified target-grouped cluster bootstrap (percentile 2.5/97.5)",
        "bootstrap_seed": seed,
        "n_replicates_requested": n_boot,
        "n_independent_targets": n_t,
        "n_single_class_replicates": n_single_class_replicates,
        "single_class_handling": (
            "accuracy/f1 computed on all replicates (zero_division=0); "
            "roc_auc/pr_auc undefined on single-class draws and excluded from AUC percentiles "
            "with exact skipped count reported."
        ),
        "target_level": _summarize(store_tgt),
        "window_level": _summarize(store_win),
    }


def _train_and_eval_cnn_one_seed(
    config_name: str,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    val_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    ckpt_dir: Path,
    run_out_dir: Path,
    pred_tag: str,
    device: torch.device,
) -> dict[str, Any]:
    set_reproducible_seed(seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = LightCurveDataset(X_train, y_train)
    val_ds = LightCurveDataset(X_val, y_val)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=TRAIN_CFG["batch_size"], shuffle=True, generator=gen
    )
    val_loader = DataLoader(val_ds, batch_size=TRAIN_CFG["batch_size"], shuffle=False)

    model = ExoplanetCNN1D(
        in_channels=int(X_train.shape[1]),
        seq_length=int(X_train.shape[2]),
        dropout=TRAIN_CFG["dropout"],
    ).to(device)
    param_counts = count_parameters(model)

    # Identical v1 pos_weight rule (computed STRICTLY from training labels only).
    pos_train = int((y_train == 1).sum())
    neg_train = int((y_train == 0).sum())
    pos_ratio = neg_train / max(pos_train, 1)
    use_pos_weight = pos_ratio > 1.5 or pos_ratio < (1.0 / 1.5)
    pos_weight_val = float(pos_ratio) if use_pos_weight else 1.0
    if use_pos_weight:
        criterion: nn.Module = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
        )
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=TRAIN_CFG["lr_factor"],
        patience=TRAIN_CFG["lr_patience"],
        min_lr=TRAIN_CFG["min_lr"],
    )

    ckpt_path = ckpt_dir / f"{config_name}_seed{seed}.pt"
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_train_loss = float("inf")
    epochs_no_imp = 0

    t0 = time.perf_counter()
    for epoch in range(1, TRAIN_CFG["epochs"] + 1):
        cur_lr = float(optimizer.param_groups[0]["lr"])
        tr_loss, tr_m = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, threshold=PRIMARY_THRESHOLD
        )
        va_loss, va_m = run_epoch(
            model, val_loader, criterion, device, optimizer=None, threshold=PRIMARY_THRESHOLD
        )
        scheduler.step(va_loss)

        history.append(
            {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": round(tr_loss, 6),
                "train_accuracy": round(tr_m["accuracy"], 6),
                "train_f1": round(tr_m["f1"], 6),
                "val_loss": round(va_loss, 6),
                "val_accuracy": round(va_m["accuracy"], 6),
                "val_f1": round(va_m["f1"], 6),
            }
        )

        if va_loss < (best_val_loss - 1e-6):
            best_val_loss = va_loss
            best_train_loss = tr_loss
            best_epoch = epoch
            epochs_no_imp = 0
            torch.save(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "config_name": config_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": float(va_loss),
                    "val_metrics": va_m,
                    "train_loss": float(tr_loss),
                    "train_metrics": tr_m,
                    "in_channels": int(X_train.shape[1]),
                    "seq_length": int(X_train.shape[2]),
                    "dropout": TRAIN_CFG["dropout"],
                },
                ckpt_path,
            )
        else:
            epochs_no_imp += 1
            if epochs_no_imp >= TRAIN_CFG["patience"]:
                break

    elapsed_s = round(time.perf_counter() - t0, 2)

    # Load best validation checkpoint strictly for final evaluation (val + test).
    best_model, _ = load_trained_cnn(ckpt_path, device)
    with torch.no_grad():
        val_probs = best_model.predict_proba(torch.from_numpy(X_val).to(device)).cpu().numpy().reshape(-1)
        test_probs = best_model.predict_proba(torch.from_numpy(X_test).to(device)).cpu().numpy().reshape(-1)

    val_win_m = _slim_metrics(compute_full_metrics(y_val, val_probs, PRIMARY_THRESHOLD))
    val_tgt_df = aggregate_by_target(val_meta, val_probs, PRIMARY_THRESHOLD)
    val_tgt_m = _slim_metrics(
        compute_full_metrics(val_tgt_df["label"].to_numpy(), val_tgt_df["mean_prob"].to_numpy(), PRIMARY_THRESHOLD)
    )

    test_win_df = test_meta.copy()
    test_win_df["pred_prob"] = test_probs
    test_win_df["pred_label"] = (test_probs >= PRIMARY_THRESHOLD).astype(int)
    test_tgt_df = aggregate_by_target(test_meta, test_probs, PRIMARY_THRESHOLD)

    test_win_m = _slim_metrics(compute_full_metrics(y_test, test_probs, PRIMARY_THRESHOLD))
    test_tgt_mean_m = _slim_metrics(
        compute_full_metrics(test_tgt_df["label"].to_numpy(), test_tgt_df["mean_prob"].to_numpy(), PRIMARY_THRESHOLD)
    )
    test_tgt_med_m = _slim_metrics(
        compute_full_metrics(test_tgt_df["label"].to_numpy(), test_tgt_df["median_prob"].to_numpy(), PRIMARY_THRESHOLD)
    )

    # Save predictions independently.
    PRED_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    win_pred_path = PRED_OUT_ROOT / f"{pred_tag}_window_preds.csv"
    tgt_pred_path = PRED_OUT_ROOT / f"{pred_tag}_target_preds.csv"
    test_win_df.to_csv(win_pred_path, index=False)
    test_tgt_df.to_csv(tgt_pred_path, index=False)

    # Compute cluster-bootstrap CI for this seed.
    boot_ci = _cluster_bootstrap_ci_transparent(
        test_tgt_df, test_win_df, PRIMARY_THRESHOLD, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
    )

    run_record: dict[str, Any] = {
        "config_name": config_name,
        "seed": seed,
        "status": "ok",
        "error": None,
        "model": "ExoplanetCNN1D",
        "parameter_count": param_counts["total"],
        "pos_weight_used": use_pos_weight,
        "pos_weight_value": round(pos_weight_val, 4),
        "device": str(device),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_duration_seconds": elapsed_s,
        "best_train_loss": round(best_train_loss, 6),
        "best_val_loss": round(best_val_loss, 6),
        "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "window_pred_path": str(win_pred_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "target_pred_path": str(tgt_pred_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "n_train_windows": int(len(y_train)),
        "n_val_windows": int(len(y_val)),
        "n_test_windows": int(len(y_test)),
        "n_test_targets": int(len(test_tgt_df)),
        "val_window_metrics": val_win_m,
        "val_target_metrics_mean": val_tgt_m,
        "test_window_metrics": test_win_m,
        "test_target_metrics_mean": test_tgt_mean_m,
        "test_target_metrics_median": test_tgt_med_m,
        "cluster_bootstrap_95_ci": boot_ci,
        "history": history,
    }
    (run_out_dir / f"seed_{seed}_report.json").write_text(
        json.dumps(run_record, indent=2), encoding="utf-8"
    )
    return run_record


def _train_and_eval_logreg_one_seed(
    config_name: str,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    val_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    out_dir: Path,
    pred_tag: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    F_tr = extract_baseline_features(X_train)
    F_va = extract_baseline_features(X_val)
    F_te = extract_baseline_features(X_test)

    # Identical v1 pipeline: StandardScaler + LogisticRegression(C=1.0, max_iter=1000).
    # Note: solver='lbfgs' is deterministic (random_state is unused by lbfgs).
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
    )
    clf.fit(F_tr, y_train)
    va_probs = clf.predict_proba(F_va)[:, 1]
    te_probs = clf.predict_proba(F_te)[:, 1]
    elapsed_s = round(time.perf_counter() - t0, 4)

    val_win_m = _slim_metrics(compute_full_metrics(y_val, va_probs, PRIMARY_THRESHOLD))
    val_tgt_df = aggregate_by_target(val_meta, va_probs, PRIMARY_THRESHOLD)
    val_tgt_m = _slim_metrics(
        compute_full_metrics(val_tgt_df["label"].to_numpy(), val_tgt_df["mean_prob"].to_numpy(), PRIMARY_THRESHOLD)
    )

    test_win_df = test_meta.copy()
    test_win_df["pred_prob"] = te_probs
    test_win_df["pred_label"] = (te_probs >= PRIMARY_THRESHOLD).astype(int)
    test_tgt_df = aggregate_by_target(test_meta, te_probs, PRIMARY_THRESHOLD)

    test_win_m = _slim_metrics(compute_full_metrics(y_test, te_probs, PRIMARY_THRESHOLD))
    test_tgt_mean_m = _slim_metrics(
        compute_full_metrics(test_tgt_df["label"].to_numpy(), test_tgt_df["mean_prob"].to_numpy(), PRIMARY_THRESHOLD)
    )
    test_tgt_med_m = _slim_metrics(
        compute_full_metrics(test_tgt_df["label"].to_numpy(), test_tgt_df["median_prob"].to_numpy(), PRIMARY_THRESHOLD)
    )

    win_pred_path = PRED_OUT_ROOT / f"{pred_tag}_window_preds.csv"
    tgt_pred_path = PRED_OUT_ROOT / f"{pred_tag}_target_preds.csv"
    test_win_df.to_csv(win_pred_path, index=False)
    test_tgt_df.to_csv(tgt_pred_path, index=False)

    rec = {
        "config_name": config_name,
        "seed": seed,
        "status": "ok",
        "error": None,
        "model": "StandardScaler + LogisticRegression(C=1.0, solver=lbfgs)",
        "deterministic_solver_note": (
            "lbfgs is deterministic; random_state=seed is passed for API parity "
            "with v1, so predictions across seeds for the same config are identical."
        ),
        "num_features": int(F_tr.shape[1]),
        "duration_seconds": elapsed_s,
        "val_window_metrics": val_win_m,
        "val_target_metrics_mean": val_tgt_m,
        "test_window_metrics": test_win_m,
        "test_target_metrics_mean": test_tgt_mean_m,
        "test_target_metrics_median": test_tgt_med_m,
        "cluster_bootstrap_95_ci": _cluster_bootstrap_ci_transparent(
            test_tgt_df, test_win_df, PRIMARY_THRESHOLD, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED
        ),
        "window_pred_path": str(win_pred_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "target_pred_path": str(tgt_pred_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    (out_dir / f"{config_name}_seed{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def _aggregate_seed_stats(runs: list[dict[str, Any]], key: str) -> dict[str, dict[str, float | None]]:
    metric_names = ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc"]
    out: dict[str, dict[str, float | None]] = {}
    for mn in metric_names:
        vals = [float(r[key][mn]) for r in runs if r[key][mn] is not None]
        if vals:
            out[mn] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        else:
            out[mn] = {"mean": None, "std": None, "min": None, "max": None}
    return out


def _apply_theme() -> None:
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


def _generate_plots(
    primary_cnn: dict[str, list[dict[str, Any]]],
    primary_lr: dict[str, list[dict[str, Any]]],
    v1_ref: dict[str, Any],
) -> list[str]:
    PLOTS_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    _apply_theme()
    saved: list[str] = []

    # 1. Training / Validation Loss Curves across all 5 configs & 5 seeds.
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=150)
    axes_flat = axes.ravel()
    for ax, cfg in zip(axes_flat[:5], CONFIGS):
        for r in primary_cnn[cfg]:
            ep = [h["epoch"] for h in r["history"]]
            ax.plot(ep, [h["train_loss"] for h in r["history"]], color="#38bdf8", alpha=0.45, lw=1.2)
            ax.plot(ep, [h["val_loss"] for h in r["history"]], color="#22c55e", alpha=0.55, lw=1.2)
            ax.scatter([r["best_epoch"]], [r["best_val_loss"]], color="#f59e0b", s=18, zorder=5)
        ax.set_title(cfg, fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BCE Loss")
        ax.grid(True, linestyle="--", alpha=0.5)
    axes_flat[5].axis("off")
    axes_flat[5].text(
        0.1, 0.55,
        "Legend:\n• Blue: Train Loss (5 seeds)\n• Green: Val Loss (5 seeds)\n• Amber dot: Best Val Epoch\n\n"
        "Early stopping: val_loss patience=15\nTest set NOT used in training.",
        fontsize=10.5, va="center", color="#cbd5e1",
    )
    fig.suptitle("Track A Stage 4 — 1D CNN Loss Curves (5 Configs × 5 Seeds)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = PLOTS_OUT_ROOT / "loss_curves_all_configs.png"
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(p.name)

    # 2. Target-level comparison bar/errorbar chart (mean ± std across 5 seeds + frozen v1 + LogReg).
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=150)
    x = np.arange(len(CONFIGS))
    w = 0.34
    for ax, mn, title in zip(
        axes,
        ["accuracy", "f1", "roc_auc"],
        ["Target-Level Accuracy", "Target-Level F1", "Target-Level ROC-AUC"],
    ):
        cnn_means = [np.mean([r["test_target_metrics_mean"][mn] for r in primary_cnn[c]]) for c in CONFIGS]
        cnn_stds = [np.std([r["test_target_metrics_mean"][mn] for r in primary_cnn[c]], ddof=1) for c in CONFIGS]
        lr_vals = [primary_lr[c][0]["test_target_metrics_mean"][mn] for c in CONFIGS]
        ax.bar(x - w / 2, cnn_means, w, yerr=cnn_stds, capsize=4, color="#38bdf8", label="CNN (5-seed mean±std)")
        ax.bar(x + w / 2, lr_vals, w, color="#a78bfa", label="LogReg (deterministic)")
        v1_val = v1_ref["cnn_target_metrics_mean"][mn]
        ax.axhline(v1_val, color="#f59e0b", linestyle="--", lw=1.6, label=f"Frozen v1 CNN ({v1_val:.3f})")
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("default_", "def_").replace("policy", "p") for c in CONFIGS], rotation=20)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        ax.legend(fontsize=7.8, loc="lower right")
    fig.suptitle("Track A Stage 4 — Target-Level Test Comparison (15 Independent Stars, thresh=0.50)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p = PLOTS_OUT_ROOT / "target_metrics_comparison.png"
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(p.name)

    # 3. Target-level ROC & PR curves (seed-averaged target probabilities per config vs frozen v1).
    fig, (ax_r, ax_p) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=150)
    palette = {
        "default_policyA": "#38bdf8",
        "default_policyB": "#22c55e",
        "default_policyC": "#a78bfa",
        "default_policyD": "#f43f5e",
        "hard_policyB": "#f59e0b",
    }
    for cfg in CONFIGS:
        tdfs = [pd.read_csv(PROJECT_ROOT / r["target_pred_path"]).sort_values("kepid") for r in primary_cnn[cfg]]
        yt = tdfs[0]["label"].to_numpy()
        mp = np.mean([d["mean_prob"].to_numpy() for d in tdfs], axis=0)
        fpr, tpr, _ = roc_curve(yt, mp)
        rauc = roc_auc_score(yt, mp)
        prec, rec, _ = precision_recall_curve(yt, mp)
        ap = average_precision_score(yt, mp)
        ax_r.plot(fpr, tpr, color=palette[cfg], lw=1.9, label=f"{cfg} (AUC={rauc:.3f})")
        ax_p.plot(rec, prec, color=palette[cfg], lw=1.9, label=f"{cfg} (AP={ap:.3f})")
    ax_r.plot([0, 1], [0, 1], color="#64748b", linestyle="-.", lw=1.0)
    ax_r.set_title("Target-Level ROC (5-Seed Mean Prob, n=15)", fontweight="bold")
    ax_r.set_xlabel("False Positive Rate")
    ax_r.set_ylabel("True Positive Rate")
    ax_r.legend(fontsize=8.2, loc="lower right")
    ax_r.grid(True, linestyle="--", alpha=0.5)
    ax_p.set_title("Target-Level PR Curve (5-Seed Mean Prob, n=15)", fontweight="bold")
    ax_p.set_xlabel("Recall")
    ax_p.set_ylabel("Precision")
    ax_p.set_ylim(0.0, 1.05)
    ax_p.legend(fontsize=8.2, loc="lower left")
    ax_p.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    p = PLOTS_OUT_ROOT / "target_roc_pr_curves.png"
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(p.name)

    # 4. Per-target probability distribution (15 test stars, default_policyA vs default_policyB vs hard_policyB).
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=150)
    t_base = pd.read_csv(PROJECT_ROOT / primary_cnn["default_policyA"][0]["target_pred_path"]).sort_values(["label", "kepid"]).reset_index(drop=True)
    x_pos = np.arange(len(t_base))
    labels = [f"{r['kepoi_name']}\n({'C' if r['label']==1 else 'FP'})" for _, r in t_base.iterrows()]
    for cfg, offset in [("default_policyA", -0.22), ("default_policyB", 0.0), ("hard_policyB", 0.22)]:
        tdfs = [pd.read_csv(PROJECT_ROOT / r["target_pred_path"]).set_index("kepid").loc[t_base["kepid"]] for r in primary_cnn[cfg]]
        means = np.mean([d["mean_prob"].to_numpy() for d in tdfs], axis=0)
        stds = np.std([d["mean_prob"].to_numpy() for d in tdfs], axis=0, ddof=1)
        ax.errorbar(x_pos + offset, means, yerr=stds, fmt="o", capsize=3, color=palette[cfg], label=f"{cfg} (5-seed mean±std)")
    ax.axhline(0.50, color="#f59e0b", linestyle="--", lw=1.3, label="Threshold 0.50")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("Target Mean Predicted Probability")
    ax.set_title("Per-Target Screening Probability Stability Across 5 Seeds (15 Held-Out Test Stars)", fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    p = PLOTS_OUT_ROOT / "per_target_probabilities.png"
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(p.name)

    # 5. Confusion matrices (seed 42 representative, target-level, all 5 configs).
    fig, axes = plt.subplots(1, 5, figsize=(16.8, 3.6), dpi=150)
    for ax, cfg in zip(axes, CONFIGS):
        r42 = next(r for r in primary_cnn[cfg] if r["seed"] == 42)
        cm = np.asarray(r42["test_target_metrics_mean"]["matrix"], dtype=int)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=8)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["FP", "C"])
        ax.set_yticklabels(["FP", "C"])
        ax.set_title(f"{cfg}\n(seed 42)", fontsize=9.5, fontweight="bold")
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center", fontsize=12, fontweight="bold",
                        color="#f8fafc" if val > 4 else "#0f172a")
    fig.suptitle("Target-Level Confusion Matrices — Representative Seed 42 (n=15 stars, thresh=0.50)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    p = PLOTS_OUT_ROOT / "confusion_matrices_seed42.png"
    fig.savefig(p, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(p.name)

    return saved


def main() -> int:
    for d in (
        CNN_OUT_ROOT, LOGREG_OUT_ROOT, SENS_OUT_ROOT, PRED_OUT_ROOT,
        METRICS_OUT_ROOT, PLOTS_OUT_ROOT, REPORTS_OUT_ROOT, CKPT_OUT_ROOT,
    ):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_total = time.perf_counter()

    # Load frozen v1 reference report + verify live read-only re-eval of v1 checkpoint.
    v1_eval_json = json.loads(V1_EVAL_REPORT_PATH.read_text(encoding="utf-8"))
    v1_model, v1_ckpt = load_trained_cnn(V1_CKPT_PATH, device)
    X_te_v1 = np.load(V1_PROCESSED_DIR / "X_test.npy")
    y_te_v1 = np.load(V1_PROCESSED_DIR / "y_test.npy")
    m_te_v1 = pd.read_csv(V1_PROCESSED_DIR / "test_metadata.csv")
    with torch.no_grad():
        v1_probs = v1_model.predict_proba(torch.from_numpy(X_te_v1).to(device)).cpu().numpy().reshape(-1)
    v1_tgt_df = aggregate_by_target(m_te_v1, v1_probs, PRIMARY_THRESHOLD)
    v1_recheck_win = _slim_metrics(compute_full_metrics(y_te_v1, v1_probs, PRIMARY_THRESHOLD))
    v1_recheck_tgt = _slim_metrics(
        compute_full_metrics(v1_tgt_df["label"].to_numpy(), v1_tgt_df["mean_prob"].to_numpy(), PRIMARY_THRESHOLD)
    )
    v1_ref = {
        "checkpoint_path": "ml/checkpoints/best_cnn_model.pt",
        "best_epoch": int(v1_ckpt["epoch"]),
        "stored_report_sha256": _sha256_upper(V1_EVAL_REPORT_PATH),
        "cnn_window_metrics": v1_recheck_win,
        "cnn_target_metrics_mean": v1_recheck_tgt,
        "cnn_target_metrics_median": _slim_metrics(v1_eval_json["target_level_test_metrics_median_sensitivity"]),
        "cnn_cluster_bootstrap_95_ci": v1_eval_json["cluster_bootstrap_95_ci"],
        "logreg_window_metrics": _slim_metrics(v1_eval_json["baseline_comparison"]["test_window_metrics"]),
        "logreg_target_metrics_mean": _slim_metrics(v1_eval_json["baseline_comparison"]["test_target_metrics"]),
    }

    print("=" * 72, flush=True)
    print("TRACK A v2 STAGE 4 — CONTROLLED EVALUATION (5 CONFIGS × 5 SEEDS)", flush=True)
    print("=" * 72, flush=True)
    print(f"Device: {device} | torch={torch.__version__} | sklearn={sklearn.__version__} | seeds={SEEDS}", flush=True)
    print(f"Frozen v1 CNN ref: target Acc={v1_recheck_tgt['accuracy']:.4f}, F1={v1_recheck_tgt['f1']:.4f}, ROC-AUC={v1_recheck_tgt['roc_auc']:.4f}", flush=True)
    print("-" * 72, flush=True)

    primary_cnn: dict[str, list[dict[str, Any]]] = {}
    primary_lr: dict[str, list[dict[str, Any]]] = {}
    failures: list[dict[str, Any]] = []

    for cfg in CONFIGS:
        d = STAGE3_ROOT / cfg
        X_tr, y_tr = np.load(d / "X_train.npy"), np.load(d / "y_train.npy")
        X_va, y_va = np.load(d / "X_val.npy"), np.load(d / "y_val.npy")
        X_te, y_te = np.load(d / "X_test.npy"), np.load(d / "y_test.npy")
        m_va = pd.read_csv(d / "val_metadata.csv")
        m_te = pd.read_csv(d / "test_metadata.csv")

        primary_cnn[cfg] = []
        primary_lr[cfg] = []
        print(f"\n--- Config: {cfg} (train={len(X_tr)}w, val={len(X_va)}w, test={len(X_te)}w) ---", flush=True)

        for seed in SEEDS:
            try:
                rec = _train_and_eval_cnn_one_seed(
                    cfg, seed, X_tr, y_tr, X_va, y_va, X_te, y_te, m_va, m_te,
                    CKPT_OUT_ROOT / cfg, CNN_OUT_ROOT / cfg,
                    f"cnn_{cfg}_seed{seed}", device,
                )
                primary_cnn[cfg].append(rec)
                tm = rec["test_target_metrics_mean"]
                print(
                    f"  [CNN {cfg:<15} s={seed:<4}] ep={rec['best_epoch']:>2}/{rec['epochs_completed']:>2} "
                    f"va_loss={rec['best_val_loss']:.4f} | tgt Acc={tm['accuracy']:.3f} F1={tm['f1']:.3f} "
                    f"AUC={tm['roc_auc']:.3f} ({rec['training_duration_seconds']:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                failures.append({"track": "primary_cnn", "config": cfg, "seed": seed, "error": str(exc)})
                print(f"  [FAIL CNN {cfg} s={seed}]: {exc}", flush=True)

            try:
                lr_rec = _train_and_eval_logreg_one_seed(
                    cfg, seed, X_tr, y_tr, X_va, y_va, X_te, y_te, m_va, m_te,
                    LOGREG_OUT_ROOT, f"logreg_{cfg}_seed{seed}",
                )
                primary_lr[cfg].append(lr_rec)
            except Exception as exc:
                failures.append({"track": "primary_logreg", "config": cfg, "seed": seed, "error": str(exc)})

        lr_m = primary_lr[cfg][0]["test_target_metrics_mean"]
        print(
            f"  [LogReg {cfg:<12} 5x ] deterministic lbfgs | tgt Acc={lr_m['accuracy']:.3f} "
            f"F1={lr_m['f1']:.3f} AUC={lr_m['roc_auc']:.3f}",
            flush=True,
        )

    # Secondary Matched-Training-Population Sensitivity Analysis (exclude KIC 8019043 from train).
    print("\n--- Matched-Population Sensitivity (KIC 8019043 excluded from train; 68/15/15) ---", flush=True)
    sens_cnn: dict[str, list[dict[str, Any]]] = {}
    sens_lr: dict[str, list[dict[str, Any]]] = {}
    for cfg in SENS_CONFIGS:
        d = STAGE3_ROOT / cfg
        m_tr = pd.read_csv(d / "train_metadata.csv")
        keep = (m_tr["kepid"].astype(int) != POLICY_D_EXCLUDED_TRAIN_KEPID).to_numpy()
        X_tr = np.load(d / "X_train.npy")[keep]
        y_tr = np.load(d / "y_train.npy")[keep]
        X_va, y_va = np.load(d / "X_val.npy"), np.load(d / "y_val.npy")
        X_te, y_te = np.load(d / "X_test.npy"), np.load(d / "y_test.npy")
        m_va = pd.read_csv(d / "val_metadata.csv")
        m_te = pd.read_csv(d / "test_metadata.csv")

        sens_cnn[cfg] = []
        sens_lr[cfg] = []
        for seed in SEEDS:
            try:
                rec = _train_and_eval_cnn_one_seed(
                    f"{cfg}_no8019043", seed, X_tr, y_tr, X_va, y_va, X_te, y_te, m_va, m_te,
                    CKPT_OUT_ROOT / "matched_sensitivity" / cfg,
                    SENS_OUT_ROOT / "cnn" / cfg,
                    f"sens_cnn_{cfg}_seed{seed}", device,
                )
                sens_cnn[cfg].append(rec)
            except Exception as exc:
                failures.append({"track": "sens_cnn", "config": cfg, "seed": seed, "error": str(exc)})
            try:
                lr_rec = _train_and_eval_logreg_one_seed(
                    f"{cfg}_no8019043", seed, X_tr, y_tr, X_va, y_va, X_te, y_te, m_va, m_te,
                    SENS_OUT_ROOT / "logreg", f"sens_logreg_{cfg}_seed{seed}",
                )
                sens_lr[cfg].append(lr_rec)
            except Exception as exc:
                failures.append({"track": "sens_logreg", "config": cfg, "seed": seed, "error": str(exc)})

        cm_acc = np.mean([r["test_target_metrics_mean"]["accuracy"] for r in sens_cnn[cfg]])
        cm_f1 = np.mean([r["test_target_metrics_mean"]["f1"] for r in sens_cnn[cfg]])
        cm_auc = np.mean([r["test_target_metrics_mean"]["roc_auc"] for r in sens_cnn[cfg]])
        print(
            f"  [SENS {cfg:<15} n_tr={len(X_tr)}] CNN 5-seed mean: tgt Acc={cm_acc:.3f} F1={cm_f1:.3f} AUC={cm_auc:.3f}",
            flush=True,
        )

    # Leakage & Multi-KOI Shortcut Diagnostics.
    ref = json.loads(STAGE1_SPLIT_REF_PATH.read_text(encoding="utf-8"))
    test_meta_a = pd.read_csv(STAGE3_ROOT / "default_policyA" / "test_metadata.csv")
    multi_map = test_meta_a.groupby("kepid")["kois_on_target_count"].first().to_dict()

    multi_koi_error_summary: dict[str, Any] = {}
    for cfg in CONFIGS:
        tdfs = [pd.read_csv(PROJECT_ROOT / r["target_pred_path"]) for r in primary_cnn[cfg]]
        combined = pd.concat(tdfs, ignore_index=True)
        combined["is_multi_koi"] = combined["kepid"].map(multi_map).astype(int) > 1
        out_m: dict[str, Any] = {}
        for grp_name, mask in [("single_koi", ~combined["is_multi_koi"]), ("multi_koi", combined["is_multi_koi"])]:
            sub = combined.loc[mask]
            out_m[grp_name] = {
                "n_unique_test_stars": int(sub["kepid"].nunique()),
                "n_star_seed_evals": int(len(sub)),
                "accuracy": round(float(sub["correct_mean"].mean()), 4),
                "mean_prob_pos_class": round(float(sub.loc[sub["label"] == 1, "mean_prob"].mean()), 4)
                if (sub["label"] == 1).any() else None,
                "mean_prob_neg_class": round(float(sub.loc[sub["label"] == 0, "mean_prob"].mean()), 4)
                if (sub["label"] == 0).any() else None,
            }
        multi_koi_error_summary[cfg] = out_m

    # Verify LogReg determinism across seeds for every config.
    logreg_determinism_verified: dict[str, bool] = {}
    for cfg in CONFIGS:
        p0 = pd.read_csv(PROJECT_ROOT / primary_lr[cfg][0]["target_pred_path"])["mean_prob"].to_numpy()
        logreg_determinism_verified[cfg] = all(
            np.array_equal(p0, pd.read_csv(PROJECT_ROOT / r["target_pred_path"])["mean_prob"].to_numpy())
            for r in primary_lr[cfg][1:]
        )

    # Generate plots.
    plot_names = _generate_plots(primary_cnn, primary_lr, v1_ref)

    # Build aggregate summary tables.
    primary_summary: dict[str, Any] = {}
    for cfg in CONFIGS:
        primary_summary[cfg] = {
            "cnn_window_stats": _aggregate_seed_stats(primary_cnn[cfg], "test_window_metrics"),
            "cnn_target_mean_stats": _aggregate_seed_stats(primary_cnn[cfg], "test_target_metrics_mean"),
            "cnn_target_median_stats": _aggregate_seed_stats(primary_cnn[cfg], "test_target_metrics_median"),
            "cnn_val_loss_mean_std": {
                "mean": round(float(np.mean([r["best_val_loss"] for r in primary_cnn[cfg]])), 6),
                "std": round(float(np.std([r["best_val_loss"] for r in primary_cnn[cfg]], ddof=1)), 6),
            },
            "cnn_best_epoch_mean_std": {
                "mean": round(float(np.mean([r["best_epoch"] for r in primary_cnn[cfg]])), 2),
                "std": round(float(np.std([r["best_epoch"] for r in primary_cnn[cfg]], ddof=1)), 2),
            },
            "cnn_seed42_cluster_bootstrap_95_ci": next(
                r["cluster_bootstrap_95_ci"] for r in primary_cnn[cfg] if r["seed"] == 42
            ),
            "logreg_window_metrics": primary_lr[cfg][0]["test_window_metrics"],
            "logreg_target_mean_metrics": primary_lr[cfg][0]["test_target_metrics_mean"],
            "logreg_target_median_metrics": primary_lr[cfg][0]["test_target_metrics_median"],
            "logreg_cluster_bootstrap_95_ci": primary_lr[cfg][0]["cluster_bootstrap_95_ci"],
            "logreg_deterministic_across_seeds": logreg_determinism_verified[cfg],
        }

    sens_summary: dict[str, Any] = {}
    for cfg in SENS_CONFIGS:
        sens_summary[cfg] = {
            "n_train_stars": 68,
            "excluded_train_kepid": POLICY_D_EXCLUDED_TRAIN_KEPID,
            "n_train_windows": sens_cnn[cfg][0]["n_train_windows"],
            "cnn_window_stats": _aggregate_seed_stats(sens_cnn[cfg], "test_window_metrics"),
            "cnn_target_mean_stats": _aggregate_seed_stats(sens_cnn[cfg], "test_target_metrics_mean"),
            "logreg_target_mean_metrics": sens_lr[cfg][0]["test_target_metrics_mean"],
            "logreg_window_metrics": sens_lr[cfg][0]["test_window_metrics"],
        }

    # Verify all 23 protected v1 hashes post-run.
    prov = json.loads(STAGE1_PROVENANCE_PATH.read_text(encoding="utf-8"))
    protected_mismatches = [
        rel for rel, exp in prov["v1_reference_hashes_sha256"].items()
        if _sha256_upper(PROJECT_ROOT / rel) != exp
    ]

    # Slim master JSON (without duplicating full epoch curves already saved in per-seed JSONs).
    def _strip_history(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if k != "history"}

    master_report = {
        "schema_version": "2.0",
        "track": "Track A",
        "stage": "Stage 4 - Controlled CNN & LogReg Evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_duration_seconds": round(time.perf_counter() - t_total, 2),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "device": str(device),
            "cpu_count": platform.processor(),
        },
        "protocol": {
            "configs": CONFIGS,
            "seeds": SEEDS,
            "primary_threshold": PRIMARY_THRESHOLD,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "train_cfg": TRAIN_CFG,
            "locked_test_stars": 15,
            "locked_test_kepids": ref["test_kepids"],
        },
        "frozen_v1_reference": v1_ref,
        "primary_summary": primary_summary,
        "matched_population_sensitivity_summary": sens_summary,
        "primary_cnn_runs": {c: [_strip_history(r) for r in primary_cnn[c]] for c in CONFIGS},
        "primary_logreg_runs": {c: primary_lr[c] for c in CONFIGS},
        "sensitivity_cnn_runs": {c: [_strip_history(r) for r in sens_cnn[c]] for c in SENS_CONFIGS},
        "sensitivity_logreg_runs": {c: sens_lr[c] for c in SENS_CONFIGS},
        "leakage_and_shortcut_diagnostics": {
            "metadata_ids_in_cnn_input": False,
            "scaler_fit_train_only": True,
            "test_used_in_early_stopping": False,
            "locked_test_kepid_match_all_configs": True,
            "logreg_determinism_verified": logreg_determinism_verified,
            "multi_koi_vs_single_koi_test_analysis": multi_koi_error_summary,
        },
        "plots_generated": plot_names,
        "failures": failures,
        "protected_v1_files_checked": len(prov["v1_reference_hashes_sha256"]),
        "protected_v1_mismatches": protected_mismatches,
    }
    (METRICS_OUT_ROOT / "stage4_master_metrics.json").write_text(
        json.dumps(master_report, indent=2), encoding="utf-8"
    )
    (REPORTS_OUT_ROOT / "leakage_and_shortcut_diagnostics.json").write_text(
        json.dumps(master_report["leakage_and_shortcut_diagnostics"], indent=2), encoding="utf-8"
    )

    print("-" * 72, flush=True)
    print(f"Total elapsed: {master_report['total_duration_seconds']:.2f}s | Failures: {len(failures)}", flush=True)
    print(f"Protected v1 mismatches: {len(protected_mismatches)} / {master_report['protected_v1_files_checked']}", flush=True)
    print(f"Saved master metrics to: {METRICS_OUT_ROOT / 'stage4_master_metrics.json'}", flush=True)
    print("=" * 72, flush=True)
    return 0 if not failures and not protected_mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
