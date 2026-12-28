"""Evaluate the trained PyTorch 1D CNN on the held-out test split (Phase 5).

Evaluation levels:
A. Window-level evaluation (all test transit windows; note: correlated within star).
B. Target-level evaluation (independent test stars aggregated by mean predicted probability
   per kepid; median also reported as sensitivity check).

Also computes:
- Cluster-bootstrap 95% confidence intervals (resampling unique kepid stars with replacement).
- Baseline comparison: Logistic Regression on documented summary features (fit strictly on
  train, validated on val, evaluated on test — no test-set model selection).
- Plots saved under docs/model_training/:
  * confusion_matrix_window.png
  * confusion_matrix_target.png
  * roc_curve.png
  * precision_recall_curve.png
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.models.cnn_1d import ExoplanetCNN1D  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "ml" / "checkpoints"
EVAL_DIR = PROJECT_ROOT / "ml" / "evaluation"
PLOTS_DIR = PROJECT_ROOT / "docs" / "model_training"


def load_trained_cnn(checkpoint_path: Path, device: torch.device) -> tuple[ExoplanetCNN1D, dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = ExoplanetCNN1D(
        in_channels=int(ckpt["in_channels"]),
        seq_length=int(ckpt["seq_length"]),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def compute_full_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    preds = (probs >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    specificity = tn / max(tn + fp, 1)

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, probs)) if has_both else None
    pr_auc = float(average_precision_score(y_true, probs)) if has_both else None

    cls_rep = classification_report(
        y_true,
        preds,
        labels=[0, 1],
        target_names=["FALSE POSITIVE", "CONFIRMED"],
        zero_division=0,
        output_dict=True,
    )
    return {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "specificity": float(specificity),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "matrix": cm.tolist()},
        "classification_report": cls_rep,
    }


def aggregate_by_target(
    meta_df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    df = meta_df[["kepid", "kepoi_name", "koi_disposition", "label"]].copy()
    df["pred_prob"] = probs
    grouped = (
        df.groupby(["kepid", "kepoi_name", "koi_disposition", "label"], as_index=False)
        .agg(
            n_windows=("pred_prob", "count"),
            mean_prob=("pred_prob", "mean"),
            median_prob=("pred_prob", "median"),
            std_prob=("pred_prob", "std"),
            min_prob=("pred_prob", "min"),
            max_prob=("pred_prob", "max"),
        )
        .sort_values("kepid")
        .reset_index(drop=True)
    )
    grouped["std_prob"] = grouped["std_prob"].fillna(0.0)
    grouped["pred_label_mean"] = (grouped["mean_prob"] >= threshold).astype(int)
    grouped["pred_label_median"] = (grouped["median_prob"] >= threshold).astype(int)
    grouped["correct_mean"] = grouped["pred_label_mean"] == grouped["label"]
    return grouped


def cluster_bootstrap_ci(
    target_df: pd.DataFrame,
    window_df: pd.DataFrame,
    threshold: float = 0.5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, list[float] | int]]:
    """Resample independent kepid stars with replacement for 95% CIs."""
    rng = np.random.default_rng(seed)
    unique_targets = target_df["kepid"].to_numpy()
    n_t = len(unique_targets)

    # Pre-index window rows per kepid for fast bootstrap.
    win_by_target: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k, grp in window_df.groupby("kepid"):
        win_by_target[int(k)] = (grp["label"].to_numpy(), grp["pred_prob"].to_numpy())

    t_labels = target_df.set_index("kepid")["label"].to_dict()
    t_probs = target_df.set_index("kepid")["mean_prob"].to_dict()

    metrics_win: dict[str, list[float]] = {"accuracy": [], "f1": [], "roc_auc": [], "pr_auc": []}
    metrics_tgt: dict[str, list[float]] = {"accuracy": [], "f1": [], "roc_auc": [], "pr_auc": []}

    for _ in range(n_boot):
        sampled = rng.choice(unique_targets, size=n_t, replace=True)
        yt = np.asarray([t_labels[int(k)] for k in sampled], dtype=np.int64)
        pt = np.asarray([t_probs[int(k)] for k in sampled], dtype=np.float64)
        pred_t = (pt >= threshold).astype(np.int64)

        metrics_tgt["accuracy"].append(float(accuracy_score(yt, pred_t)))
        metrics_tgt["f1"].append(float(f1_score(yt, pred_t, zero_division=0)))
        if len(np.unique(yt)) == 2:
            metrics_tgt["roc_auc"].append(float(roc_auc_score(yt, pt)))
            metrics_tgt["pr_auc"].append(float(average_precision_score(yt, pt)))

        yw = np.concatenate([win_by_target[int(k)][0] for k in sampled])
        pw = np.concatenate([win_by_target[int(k)][1] for k in sampled])
        pred_w = (pw >= threshold).astype(np.int64)
        metrics_win["accuracy"].append(float(accuracy_score(yw, pred_w)))
        metrics_win["f1"].append(float(f1_score(yw, pred_w, zero_division=0)))
        if len(np.unique(yw)) == 2:
            metrics_win["roc_auc"].append(float(roc_auc_score(yw, pw)))
            metrics_win["pr_auc"].append(float(average_precision_score(yw, pw)))

    def summarize(store: dict[str, list[float]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, vals in store.items():
            if vals:
                lo, hi = np.percentile(vals, [2.5, 97.5])
                out[k] = {
                    "ci_95": [round(float(lo), 4), round(float(hi), 4)],
                    "n_valid_bootstraps": len(vals),
                }
        return out

    return {"window_level": summarize(metrics_win), "target_level": summarize(metrics_tgt)}


def extract_baseline_features(X: np.ndarray) -> np.ndarray:
    """Compute simple, interpretable summary features from (N, 2, 101) windows."""
    # Center indices [42..58] approximate the inner transit region; edges [0..25, 76..100] are OOT.
    feats: list[np.ndarray] = []
    for ch in range(X.shape[1]):
        arr = X[:, ch, :]
        center = arr[:, 42:59]
        oot = np.concatenate([arr[:, :25], arr[:, 76:]], axis=1)
        feats.extend(
            [
                arr.mean(axis=1),
                arr.std(axis=1),
                arr.min(axis=1),
                arr.max(axis=1),
                np.percentile(arr, 10, axis=1),
                np.percentile(arr, 50, axis=1),
                np.percentile(arr, 90, axis=1),
                center.mean(axis=1),
                center.min(axis=1),
                center.std(axis=1),
                oot.mean(axis=1),
                oot.std(axis=1),
                oot.mean(axis=1) - center.mean(axis=1),
                np.abs(center.min(axis=1) - oot.mean(axis=1)),
            ]
        )
    return np.column_stack(feats).astype(np.float64)


def run_baseline_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_meta: pd.DataFrame,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    F_tr = extract_baseline_features(X_train)
    F_va = extract_baseline_features(X_val)
    F_te = extract_baseline_features(X_test)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    )
    clf.fit(F_tr, y_train)

    va_probs = clf.predict_proba(F_va)[:, 1]
    te_probs = clf.predict_proba(F_te)[:, 1]

    va_metrics = compute_full_metrics(y_val, va_probs, threshold=threshold)
    te_win_metrics = compute_full_metrics(y_test, te_probs, threshold=threshold)
    te_tgt_df = aggregate_by_target(test_meta, te_probs, threshold=threshold)
    te_tgt_metrics = compute_full_metrics(
        te_tgt_df["label"].to_numpy(), te_tgt_df["mean_prob"].to_numpy(), threshold=threshold
    )

    baseline_report = {
        "model": "StandardScaler + LogisticRegression(C=1.0)",
        "num_features": int(F_tr.shape[1]),
        "features_description": (
            "14 summary statistics per channel (mean, std, min, max, p10, p50, p90, "
            "center mean/min/std, OOT mean/std, OOT-center diff, |center_min-OOT_mean|) "
            "computed purely from the (2, 101) windows."
        ),
        "val_window_metrics": va_metrics,
        "test_window_metrics": te_win_metrics,
        "test_target_metrics": te_tgt_metrics,
    }
    return baseline_report, te_probs, te_tgt_df["mean_prob"].to_numpy()


def apply_theme() -> None:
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


def plot_confusion_matrix(cm_list: list[list[int]], title: str, out_path: Path) -> None:
    cm = np.asarray(cm_list, dtype=int)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=160)
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["FALSE POSITIVE\n(0)", "CONFIRMED\n(1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True NASA Disposition")
    ax.set_title(title, fontsize=11.8, fontweight="bold", pad=12)

    thresh = cm.max() / 2.0
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = (val / total) * 100.0 if total else 0.0
            color = "#f8fafc" if val > thresh else "#0f172a"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", fontsize=12, fontweight="bold", color=color)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_roc_and_pr(
    y_win: np.ndarray,
    p_win_cnn: np.ndarray,
    y_tgt: np.ndarray,
    p_tgt_cnn: np.ndarray,
    p_win_base: np.ndarray,
    p_tgt_base: np.ndarray,
    out_dir: Path,
) -> None:
    # ROC Curve
    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=160)
    for label, yt, yp, color, ls in [
        ("1D CNN — Window", y_win, p_win_cnn, "#38bdf8", "-"),
        ("1D CNN — Target (mean)", y_tgt, p_tgt_cnn, "#22c55e", "-"),
        ("LogReg Baseline — Window", y_win, p_win_base, "#94a3b8", "--"),
        ("LogReg Baseline — Target", y_tgt, p_tgt_base, "#f59e0b", ":"),
    ]:
        fpr, tpr, _ = roc_curve(yt, yp)
        auc = roc_auc_score(yt, yp)
        ax.plot(fpr, tpr, color=color, linestyle=ls, lw=2.0, label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#475569", linestyle="-.", lw=1.0, label="Random chance (AUC = 0.500)")
    ax.set_title("ROC Curve — Held-Out Test Set (15 Independent Stars)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", fontsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(8.2, 5.8), dpi=160)
    for label, yt, yp, color, ls in [
        ("1D CNN — Window", y_win, p_win_cnn, "#38bdf8", "-"),
        ("1D CNN — Target (mean)", y_tgt, p_tgt_cnn, "#22c55e", "-"),
        ("LogReg Baseline — Window", y_win, p_win_base, "#94a3b8", "--"),
        ("LogReg Baseline — Target", y_tgt, p_tgt_base, "#f59e0b", ":"),
    ]:
        prec, rec, _ = precision_recall_curve(yt, yp)
        ap = average_precision_score(yt, yp)
        ax.plot(rec, prec, color=color, linestyle=ls, lw=2.0, label=f"{label} (PR-AUC = {ap:.3f})")
    base_pos_rate = float(np.mean(y_win))
    ax.axhline(base_pos_rate, color="#475569", linestyle="-.", lw=1.0, label=f"No-skill baseline ({base_pos_rate:.3f})")
    ax.set_title("Precision–Recall Curve — Held-Out Test Set (15 Independent Stars)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", fontsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_dir / "precision_recall_curve.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate(
    processed_dir: Path = PROCESSED_DIR,
    checkpoint_dir: Path = CHECKPOINT_DIR,
    eval_dir: Path = EVAL_DIR,
    plots_dir: Path = PLOTS_DIR,
    threshold: float = 0.5,
) -> dict[str, Any]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    apply_theme()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = checkpoint_dir / "best_cnn_model.pt"
    model, ckpt = load_trained_cnn(ckpt_path, device)

    X_train = np.load(processed_dir / "X_train.npy")
    y_train = np.load(processed_dir / "y_train.npy")
    X_val = np.load(processed_dir / "X_val.npy")
    y_val = np.load(processed_dir / "y_val.npy")
    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")
    test_meta = pd.read_csv(processed_dir / "test_metadata.csv")

    with torch.no_grad():
        xt = torch.from_numpy(X_test).to(device)
        test_probs = model.predict_proba(xt).cpu().numpy().reshape(-1)

    # A. Window-level metrics
    win_metrics = compute_full_metrics(y_test, test_probs, threshold=threshold)

    # B. Target-level metrics (aggregated by mean probability per unique kepid)
    win_pred_df = test_meta.copy()
    win_pred_df["pred_prob"] = test_probs
    win_pred_df["pred_label"] = (test_probs >= threshold).astype(int)
    win_pred_df.to_csv(eval_dir / "test_window_predictions.csv", index=False)

    tgt_pred_df = aggregate_by_target(test_meta, test_probs, threshold=threshold)
    tgt_pred_df.to_csv(eval_dir / "test_target_predictions.csv", index=False)

    tgt_metrics_mean = compute_full_metrics(
        tgt_pred_df["label"].to_numpy(),
        tgt_pred_df["mean_prob"].to_numpy(),
        threshold=threshold,
    )
    tgt_metrics_median = compute_full_metrics(
        tgt_pred_df["label"].to_numpy(),
        tgt_pred_df["median_prob"].to_numpy(),
        threshold=threshold,
    )

    # C. Cluster-bootstrap 95% CIs grouped by independent kepid stars
    bootstrap_ci = cluster_bootstrap_ci(
        tgt_pred_df, win_pred_df, threshold=threshold, n_boot=2000, seed=42
    )

    # D. Baseline comparison (fit on train only)
    baseline_report, base_win_probs, base_tgt_probs = run_baseline_logreg(
        X_train, y_train, X_val, y_val, X_test, y_test, test_meta, threshold=threshold
    )

    # E. Save evaluation plots
    plot_confusion_matrix(
        win_metrics["confusion_matrix"]["matrix"],
        f"Confusion Matrix — Window Level (n={len(y_test)}, thresh={threshold})",
        plots_dir / "confusion_matrix_window.png",
    )
    plot_confusion_matrix(
        tgt_metrics_mean["confusion_matrix"]["matrix"],
        f"Confusion Matrix — Target Level (n={len(tgt_pred_df)} stars, mean prob)",
        plots_dir / "confusion_matrix_target.png",
    )
    plot_roc_and_pr(
        y_test,
        test_probs,
        tgt_pred_df["label"].to_numpy(),
        tgt_pred_df["mean_prob"].to_numpy(),
        base_win_probs,
        base_tgt_probs,
        plots_dir,
    )

    report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "best_epoch": int(ckpt["epoch"]),
        "device": str(device),
        "classification_threshold": float(threshold),
        "threshold_selection_note": (
            "Fixed default threshold 0.50 used without tuning on the test set."
        ),
        "window_level_test_metrics": win_metrics,
        "target_level_test_metrics_mean": tgt_metrics_mean,
        "target_level_test_metrics_median_sensitivity": tgt_metrics_median,
        "cluster_bootstrap_95_ci": bootstrap_ci,
        "baseline_comparison": baseline_report,
        "target_level_predictions": tgt_pred_df.to_dict(orient="records"),
        "scientific_disclaimer": (
            "Pilot evaluation across only 15 independent Kepler test stars. "
            "Windows from the same star share host-star variability and orbital parameters "
            "and are NOT independent observations. Model outputs are screening scores, "
            "not scientific confirmation of an exoplanet."
        ),
    }

    (eval_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("=" * 72)
    print("PHASE 5 MODEL EVALUATION REPORT (HELD-OUT TEST SET)")
    print("=" * 72)
    print(f"Checkpoint     : {ckpt_path} (best epoch {ckpt['epoch']})")
    print(f"Threshold      : {threshold:.2f} (fixed, not tuned on test labels)")
    print("-" * 72)
    print("A. WINDOW-LEVEL (353 windows — correlated within 15 stars):")
    print(
        f"   Acc={win_metrics['accuracy']:.4f} | Prec={win_metrics['precision']:.4f} | "
        f"Rec={win_metrics['recall']:.4f} | F1={win_metrics['f1']:.4f} | "
        f"Spec={win_metrics['specificity']:.4f} | ROC-AUC={win_metrics['roc_auc']:.4f} | "
        f"PR-AUC={win_metrics['pr_auc']:.4f}"
    )
    print(f"   CM={win_metrics['confusion_matrix']['matrix']}")
    print("B. TARGET-LEVEL (15 independent stars, mean probability):")
    print(
        f"   Acc={tgt_metrics_mean['accuracy']:.4f} | Prec={tgt_metrics_mean['precision']:.4f} | "
        f"Rec={tgt_metrics_mean['recall']:.4f} | F1={tgt_metrics_mean['f1']:.4f} | "
        f"Spec={tgt_metrics_mean['specificity']:.4f} | ROC-AUC={tgt_metrics_mean['roc_auc']:.4f} | "
        f"PR-AUC={tgt_metrics_mean['pr_auc']:.4f}"
    )
    print(f"   CM={tgt_metrics_mean['confusion_matrix']['matrix']}")
    print("C. CLUSTER-BOOTSTRAP 95% CI (resampled by kepid, B=2000):")
    for lvl in ("window_level", "target_level"):
        ci = bootstrap_ci[lvl]
        print(
            f"   {lvl:<13}: Acc {ci['accuracy']['ci_95']} | F1 {ci['f1']['ci_95']} | "
            f"ROC-AUC {ci['roc_auc']['ci_95']} | PR-AUC {ci['pr_auc']['ci_95']}"
        )
    bw = baseline_report["test_window_metrics"]
    bt = baseline_report["test_target_metrics"]
    print("D. BASELINE (Logistic Regression on 28 window summary features):")
    print(
        f"   Window : Acc={bw['accuracy']:.4f} | F1={bw['f1']:.4f} | "
        f"ROC-AUC={bw['roc_auc']:.4f} | PR-AUC={bw['pr_auc']:.4f}"
    )
    print(
        f"   Target : Acc={bt['accuracy']:.4f} | F1={bt['f1']:.4f} | "
        f"ROC-AUC={bt['roc_auc']:.4f} | PR-AUC={bt['pr_auc']:.4f}"
    )
    print("-" * 72)
    print(f"Report saved to: {eval_dir / 'evaluation_report.json'}")
    print("=" * 72)
    return report


if __name__ == "__main__":
    evaluate()
