"""ExoSight — Stage B4: Track B Model Training, Evaluation, Calibration & Ch0 Ablation.

Protocol: ExoSight-TrackB-v2.0.1-FROZEN
Authorized runs (40 total):
  - Primary 2-channel: 3 configs (default_policyA, default_policyB, hard_policyB)
    x 5 seeds (42, 123, 2024, 3407, 7777) x {ExoplanetCNN1D, LogReg} = 30 runs
  - Channel-0-only ablation (Option 1): default_policyB only
    x 5 seeds x {ExoplanetCNN1D, LogReg} = 10 runs (in-memory X[:, 1, :] = 0.0)

Strict isolation:
  - Reads ONLY frozen Stage B3 arrays/metadata under data/processed_v2/trackB/
    and read-only provenance/verification files.
  - Writes EXCLUSIVELY under data/evaluation_v2/trackB/stageB4/.
  - Never modifies v1, Track A, B1, B2, B3, frontend, or backend files.
  - Never uses test set during training, scaling, LR scheduling, early stopping,
    checkpoint selection, threshold tuning, or seed/policy selection.
  - Fixed probability threshold = 0.50; unweighted BCEWithLogitsLoss (pos_weight=1.0).
"""

from __future__ import annotations

import hashlib
import json
import platform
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
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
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
    extract_baseline_features,
    load_trained_cnn,
)
from ml.models.cnn_1d import ExoplanetCNN1D, count_parameters  # noqa: E402
from ml.training.train_cnn import (  # noqa: E402
    LightCurveDataset,
    run_epoch,
    set_reproducible_seed,
)

# ---------------------------------------------------------------------------
# Frozen paths, hashes, and protocol constants
# ---------------------------------------------------------------------------
PROTOCOL_ID = "ExoSight-TrackB-v2.0.1-FROZEN"
CATALOG_PATH = PROJECT_ROOT / "data" / "raw" / "koi_catalog.csv"
EXPECTED_CATALOG_SHA256 = "D5B59E564C36806391D940F37434628603B619F02130C27648BA36584C7A1071"
TRACKA_PROV_PATH = PROJECT_ROOT / "data" / "metadata_v2" / "trackA" / "koi_provenance_v2.json"
TRACKA_PILOT_PATH = PROJECT_ROOT / "data" / "metadata" / "pilot_targets.csv"
B1_DIR = PROJECT_ROOT / "data" / "metadata_v2" / "trackB"
B2_VER_PATH = (
    PROJECT_ROOT / "data" / "raw_v2" / "lightcurves" / "trackB" / "reports" / "acquisition_verification_trackB_v2.json"
)
B3_ROOT = PROJECT_ROOT / "data" / "processed_v2" / "trackB"
B3_SUMMARY_PATH = B3_ROOT / "trackB_stageB3_summary.json"

EXPECTED_B1_HASHES = {
    "selection_queue_v2.csv": "6E3265ECF05DFE4688DC72D97A8192EE74ED35594F0BA04085499E2C1542C7CD",
    "trackB_selection_ledger.csv": "0BA75AC94E520A33238F92A3C6B436AD1E61E6604068F218B3500320768DCD13",
    "trackB_split_reference_v2.json": "9787315C66962E2837B841A4954F2B36BA735C85C6ABBC03D8772A64F666E66B",
    "trackB_cohort_balance_v2.json": "A78AC251F7ACBE6C1074F94A75B47B1F4CF64E41BEE3F047495D604F84FCAD35",
    "trackB_selection_manifest_v2.json": "66662E1ED4BD7EF38064586B59452CB4764D12323A24BD7396311AE7A0E4C06A",
}

EXPECTED_B3_EXTRA_JSON_HASHES = {
    "trackB_stageB3_summary.json": "FADBAC0590E7223C5825FC3EE23C427320DD94E65E3AB53D908DDAB0224473BD",
    "default_policyA/preprocessing_config_v2.json": "341CE817671C19304C7681C43AD8267AC2806F6CC6CABF9A2EE71F5898BFED5A",
    "default_policyA/preprocessing_report_v2.json": "6D732B56514D641A4FE4C08E6463F782C047C8E33D891CB150BF87DB0B51056B",
    "default_policyB/preprocessing_config_v2.json": "1E81B0B793657F1A934BBDAE85CDAEFD6CB9DBB12FC503C11E6C46657B84287C",
    "default_policyB/preprocessing_report_v2.json": "54C570EFBBEA7F320396C7ECC65A9FDE9BA53C7CB90D5373985E34BCC9B9C494",
    "hard_policyB/preprocessing_config_v2.json": "F65EAB8807E642508F3F9BB8BA792761BC37AD6D61E22F7957A0A9E119B2331B",
    "hard_policyB/preprocessing_report_v2.json": "66434920AAC12C075FEC0DD60D7515BE994394F0ECCB7401C0862CC3510265D9",
}

CONFIGS = ["default_policyA", "default_policyB", "hard_policyB"]
ABLATION_CONFIG = "default_policyB"
SEEDS = [42, 123, 2024, 3407, 7777]
PRIMARY_THRESHOLD = 0.50
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
TARGET_ECE_BINS = 5
WINDOW_ECE_BINS = 10
ELIGIBLE_COHORT_PREVALENCE = 1879 / 6172  # exact 0.3044394037589112 (~30.44%)
LOG_LOSS_CLIP_EPS = 1e-15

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
    "pos_weight": 1.0,
    "threshold": PRIMARY_THRESHOLD,
}

# Output directories
OUT_ROOT = PROJECT_ROOT / "data" / "evaluation_v2" / "trackB" / "stageB4"
DIR_PREFLIGHT = OUT_ROOT / "preflight"
DIR_CKPT = OUT_ROOT / "checkpoints"
DIR_PRIMARY_CNN = OUT_ROOT / "primary_cnn"
DIR_PRIMARY_LR = OUT_ROOT / "primary_logreg"
DIR_CH0 = OUT_ROOT / "ch0_ablation"
DIR_PRED = OUT_ROOT / "predictions"
DIR_METRICS = OUT_ROOT / "metrics"
DIR_CAL = OUT_ROOT / "calibration"
DIR_BOOT = OUT_ROOT / "bootstrap"
DIR_PLOTS = OUT_ROOT / "plots"
DIR_REPORTS = OUT_ROOT / "reports"


def _sha256_upper(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _safe_float(x: float | None, digits: int = 6) -> float | None:
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), digits)


def _compute_predictive_values(tn: int, fp: int, fn: int, tp: int, pi: float) -> dict[str, Any]:
    sens = tp / (tp + fn) if (tp + fn) > 0 else None
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    bal_ppv = tp / (tp + fp) if (tp + fp) > 0 else None
    bal_npv = tn / (tn + fn) if (tn + fn) > 0 else None
    adj_ppv: float | None = None
    adj_npv: float | None = None
    if sens is not None and spec is not None:
        ppv_den = sens * pi + (1.0 - spec) * (1.0 - pi)
        npv_den = (1.0 - sens) * pi + spec * (1.0 - pi)
        adj_ppv = (sens * pi / ppv_den) if ppv_den > 0 else None
        adj_npv = (spec * (1.0 - pi) / npv_den) if npv_den > 0 else None
    return {
        "balanced_cohort_ppv": _safe_float(bal_ppv),
        "balanced_cohort_npv": _safe_float(bal_npv),
        "eligible_cohort_prevalence_pi": round(float(pi), 6),
        "eligible_cohort_prevalence_label": "30.44% (1,879 / 6,172 eligible source cohort — NOT real-world prevalence)",
        "prevalence_adjusted_ppv_3044": _safe_float(adj_ppv),
        "prevalence_adjusted_npv_3044": _safe_float(adj_npv),
    }


def _compute_metrics_full(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = PRIMARY_THRESHOLD,
    pi: float = ELIGIBLE_COHORT_PREVALENCE,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    pr = np.asarray(probs, dtype=np.float64)
    preds = (pr >= threshold).astype(np.int64)
    cm = confusion_matrix(yt, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    has_both = len(np.unique(yt)) == 2
    roc_auc = float(roc_auc_score(yt, pr)) if has_both else None
    pr_auc = float(average_precision_score(yt, pr)) if has_both else None
    brier = float(brier_score_loss(yt, pr))
    pr_clip = np.clip(pr, LOG_LOSS_CLIP_EPS, 1.0 - LOG_LOSS_CLIP_EPS)
    ll = float(log_loss(yt, pr_clip, labels=[0, 1]))
    pv = _compute_predictive_values(tn, fp, fn, tp, pi)
    return {
        "n_samples": int(len(yt)),
        "n_confirmed": int((yt == 1).sum()),
        "n_false_positive": int((yt == 0).sum()),
        "threshold": float(threshold),
        "accuracy": _safe_float(float(accuracy_score(yt, preds))),
        "precision": _safe_float(float(precision_score(yt, preds, zero_division=0))),
        "recall": _safe_float(float(recall_score(yt, preds, zero_division=0))),
        "f1": _safe_float(float(f1_score(yt, preds, zero_division=0))),
        "specificity": _safe_float(spec),
        "roc_auc": _safe_float(roc_auc),
        "pr_auc": _safe_float(pr_auc),
        "brier_score": _safe_float(brier),
        "log_loss": _safe_float(ll),
        "log_loss_clip_eps": LOG_LOSS_CLIP_EPS,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm.tolist(),
        **pv,
    }


def _compute_ece_and_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    pr = np.asarray(probs, dtype=np.float64)
    n_total = len(yt)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_out: list[dict[str, Any]] = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i < n_bins - 1:
            mask = (pr >= lo) & (pr < hi)
        else:
            mask = (pr >= lo) & (pr <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_out.append(
                {
                    "bin_index": i,
                    "bin_lo": round(lo, 4),
                    "bin_hi": round(hi, 4),
                    "n_samples": 0,
                    "mean_confidence": None,
                    "observed_frequency": None,
                    "abs_gap": None,
                    "skipped_empty": True,
                }
            )
            continue
        conf = float(np.mean(pr[mask]))
        freq = float(np.mean(yt[mask]))
        gap = abs(freq - conf)
        ece += (cnt / max(n_total, 1)) * gap
        bins_out.append(
            {
                "bin_index": i,
                "bin_lo": round(lo, 4),
                "bin_hi": round(hi, 4),
                "n_samples": cnt,
                "mean_confidence": round(conf, 6),
                "observed_frequency": round(freq, 6),
                "abs_gap": round(gap, 6),
                "skipped_empty": False,
            }
        )
    non_empty = sum(1 for b in bins_out if not b["skipped_empty"])
    return {
        "n_bins_configured": n_bins,
        "n_bins_non_empty": non_empty,
        "n_bins_empty_skipped": n_bins - non_empty,
        "n_samples_total": n_total,
        "ece": round(float(ece), 6),
        "brier_score": round(float(brier_score_loss(yt, pr)), 6),
        "log_loss": round(float(log_loss(yt, np.clip(pr, LOG_LOSS_CLIP_EPS, 1.0 - LOG_LOSS_CLIP_EPS), labels=[0, 1])), 6),
        "bins": bins_out,
        "small_sample_caution": (
            f"ECE estimated on n={n_total} with {n_bins} equal-width bins; small-sample bin noise can "
            "substantially distort reliability estimates and ECE (especially for n=45 targets or n=37 single-KOI subset)."
        ),
    }


def _cluster_bootstrap_ci(
    target_df: pd.DataFrame,
    window_df: pd.DataFrame,
    threshold: float = PRIMARY_THRESHOLD,
    n_boot: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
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

    tgt_keys = ("accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc", "brier_score", "log_loss")
    win_keys = ("accuracy", "f1", "roc_auc", "pr_auc", "brier_score", "log_loss")
    store_tgt: dict[str, list[float]] = {k: [] for k in tgt_keys}
    store_win: dict[str, list[float]] = {k: [] for k in win_keys}
    n_single_class = 0

    for _ in range(n_boot):
        sampled = rng.choice(unique_targets, size=n_t, replace=True)
        yt = np.asarray([t_labels[int(k)] for k in sampled], dtype=np.int64)
        pt = np.asarray([t_probs[int(k)] for k in sampled], dtype=np.float64)
        pred_t = (pt >= threshold).astype(np.int64)

        cm = confusion_matrix(yt, pred_t, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        store_tgt["accuracy"].append(float(accuracy_score(yt, pred_t)))
        store_tgt["precision"].append(float(precision_score(yt, pred_t, zero_division=0)))
        store_tgt["recall"].append(float(recall_score(yt, pred_t, zero_division=0)))
        store_tgt["f1"].append(float(f1_score(yt, pred_t, zero_division=0)))
        if (tn + fp) > 0:
            store_tgt["specificity"].append(tn / (tn + fp))
        store_tgt["brier_score"].append(float(brier_score_loss(yt, pt)))
        store_tgt["log_loss"].append(float(log_loss(yt, np.clip(pt, LOG_LOSS_CLIP_EPS, 1.0 - LOG_LOSS_CLIP_EPS), labels=[0, 1])))

        yw = np.concatenate([win_by_target[int(k)][0] for k in sampled])
        pw = np.concatenate([win_by_target[int(k)][1] for k in sampled])
        pred_w = (pw >= threshold).astype(np.int64)
        store_win["accuracy"].append(float(accuracy_score(yw, pred_w)))
        store_win["f1"].append(float(f1_score(yw, pred_w, zero_division=0)))
        store_win["brier_score"].append(float(brier_score_loss(yw, pw)))
        store_win["log_loss"].append(float(log_loss(yw, np.clip(pw, LOG_LOSS_CLIP_EPS, 1.0 - LOG_LOSS_CLIP_EPS), labels=[0, 1])))

        if len(np.unique(yt)) == 2:
            store_tgt["roc_auc"].append(float(roc_auc_score(yt, pt)))
            store_tgt["pr_auc"].append(float(average_precision_score(yt, pt)))
            store_win["roc_auc"].append(float(roc_auc_score(yw, pw)))
            store_win["pr_auc"].append(float(average_precision_score(yw, pw)))
        else:
            n_single_class += 1

    def _summ(store: dict[str, list[float]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, vals in store.items():
            if vals:
                lo, hi = np.percentile(vals, [2.5, 97.5])
                ci = [round(float(lo), 4), round(float(hi), 4)]
            else:
                ci = None
            out[k] = {
                "ci_95": ci,
                "n_valid_replicates": len(vals),
                "n_skipped_replicates": n_boot - len(vals),
            }
        return out

    return {
        "method": "target-grouped KIC cluster bootstrap (with replacement, percentile 2.5/97.5)",
        "conditional_note": (
            "Per-seed bootstrap CIs are conditional on that fitted model seed and reflect finite test-star "
            "sampling uncertainty only — NOT cross-seed training variance."
        ),
        "bootstrap_seed": seed,
        "n_replicates_requested": n_boot,
        "n_independent_targets": n_t,
        "n_single_class_replicates": n_single_class,
        "target_level_mean_prob": _summ(store_tgt),
        "window_level_correlated": _summ(store_win),
    }


def _aggregate_with_multiplicity(meta_df: pd.DataFrame, probs: np.ndarray, threshold: float) -> pd.DataFrame:
    agg = aggregate_by_target(meta_df, probs, threshold)
    mult_map = (
        meta_df[["kepid", "multiplicity_full_catalog", "koi_period_days", "has_candidate_sibling", "window_regime"]]
        .drop_duplicates("kepid")
    )
    return agg.merge(mult_map, on="kepid", how="left")


def _verify_all_frozen_inputs(stage_label: str) -> dict[str, Any]:
    cat_sha = _sha256_upper(CATALOG_PATH)
    if cat_sha != EXPECTED_CATALOG_SHA256:
        raise RuntimeError(f"[{stage_label}] Catalogue SHA-256 mismatch: {cat_sha}")

    b1_hashes: dict[str, str] = {}
    for fn, exp in EXPECTED_B1_HASHES.items():
        got = _sha256_upper(B1_DIR / fn)
        if got != exp:
            raise RuntimeError(f"[{stage_label}] Stage B1 hash mismatch: {fn} ({got} != {exp})")
        b1_hashes[fn] = got

    b2_rep = json.loads(B2_VER_PATH.read_text(encoding="utf-8"))
    b2_fits_cnt = len(list((PROJECT_ROOT / "data/raw_v2/lightcurves/trackB").rglob("*.fits")))
    b2_npz_cnt = len(list((PROJECT_ROOT / "data/raw_v2/lightcurves/trackB").rglob("*.npz")))
    if b2_rep.get("status") != "PASS" or b2_rep.get("targets_verified") != 300 or len(b2_rep.get("issues", [])) != 0:
        raise RuntimeError(f"[{stage_label}] Stage B2 verification report invalid!")
    if b2_fits_cnt != 4832 or b2_npz_cnt != 300:
        raise RuntimeError(f"[{stage_label}] Stage B2 disk counts mismatch: fits={b2_fits_cnt}, npz={b2_npz_cnt}")

    prov = json.loads(TRACKA_PROV_PATH.read_text(encoding="utf-8"))
    v1_refs = prov["v1_reference_hashes_sha256"]
    v1_mismatches = [rel for rel, exp in v1_refs.items() if _sha256_upper(PROJECT_ROOT / rel) != exp]
    if v1_mismatches:
        raise RuntimeError(f"[{stage_label}] Protected v1 mismatches: {v1_mismatches}")

    b3_sum = json.loads(B3_SUMMARY_PATH.read_text(encoding="utf-8"))
    b3_files = sorted(p for p in B3_ROOT.rglob("*") if p.is_file())
    if len(b3_files) != 34:
        raise RuntimeError(f"[{stage_label}] Expected 34 B3 files, found {len(b3_files)}")
    b3_tensor_hashes: dict[str, str] = {}
    for cfg in CONFIGS:
        cd = B3_ROOT / cfg
        rep = json.loads((cd / "preprocessing_report_v2.json").read_text(encoding="utf-8"))
        for fn, exp_h in b3_sum["runs"][cfg]["output_hashes_sha256"].items():
            got = _sha256_upper(cd / fn)
            if got != exp_h or got != rep["output_hashes_sha256"].get(fn):
                raise RuntimeError(f"[{stage_label}] B3 hash mismatch: {cfg}/{fn}")
            b3_tensor_hashes[f"{cfg}/{fn}"] = got

    b3_extra_checked: dict[str, str] = {}
    for rel, exp_h in EXPECTED_B3_EXTRA_JSON_HASHES.items():
        got = _sha256_upper(B3_ROOT / rel)
        if got != exp_h:
            raise RuntimeError(f"[{stage_label}] B3 extra JSON mismatch: {rel}")
        b3_extra_checked[rel] = got

    # Population, split, tensor-shape, and Track A non-overlap verification.
    pilot = pd.read_csv(TRACKA_PILOT_PATH)
    pilot_kics = set(pilot["kepid"].astype(int))
    pilot_kois = set(pilot["kepoi_name"].astype(str).str.strip())

    pop_details: dict[str, Any] = {}
    for cfg in CONFIGS:
        cd = B3_ROOT / cfg
        rep = json.loads((cd / "preprocessing_report_v2.json").read_text(encoding="utf-8"))
        ksets: dict[str, set[int]] = {}
        koisets: dict[str, set[str]] = {}
        sp_info: dict[str, Any] = {}
        for sp in ("train", "val", "test"):
            X = np.load(cd / f"X_{sp}.npy")
            y = np.load(cd / f"y_{sp}.npy")
            m = pd.read_csv(cd / f"{sp}_metadata.csv")
            assert X.ndim == 3 and X.shape[1:] == (2, 101) and X.dtype == np.float32
            assert y.ndim == 1 and len(y) == len(X) == len(m) and y.dtype == np.int64
            assert np.isfinite(X).all() and np.isfinite(y).all()
            u = m[["kepid", "koi_disposition", "multiplicity_full_catalog"]].drop_duplicates()
            ksets[sp] = set(u["kepid"].astype(int))
            koisets[sp] = set(m["kepoi_name"].astype(str).str.strip())
            sp_info[sp] = {
                "X_shape": list(X.shape),
                "unique_targets": len(u),
                "confirmed": int((u["koi_disposition"] == "CONFIRMED").sum()),
                "false_positive": int((u["koi_disposition"] == "FALSE POSITIVE").sum()),
                "single_koi": int((u["multiplicity_full_catalog"] == 1).sum()),
                "multi_koi": int((u["multiplicity_full_catalog"] > 1).sum()),
                "multi_koi_fp": int(((u["koi_disposition"] == "FALSE POSITIVE") & (u["multiplicity_full_catalog"] > 1)).sum()),
            }
        assert sp_info["train"]["unique_targets"] == 209 and sp_info["train"]["confirmed"] == 105 and sp_info["train"]["false_positive"] == 104
        assert sp_info["val"]["unique_targets"] == 45 and sp_info["val"]["confirmed"] == 22 and sp_info["val"]["false_positive"] == 23
        assert sp_info["test"]["unique_targets"] == 45 and sp_info["test"]["confirmed"] == 23 and sp_info["test"]["false_positive"] == 22
        assert sp_info["test"]["single_koi"] == 37
        assert not (ksets["train"] & ksets["val"]) and not (ksets["train"] & ksets["test"]) and not (ksets["val"] & ksets["test"])
        assert not (koisets["train"] & koisets["val"]) and not (koisets["train"] & koisets["test"]) and not (koisets["val"] & koisets["test"])
        all_k = ksets["train"] | ksets["val"] | ksets["test"]
        all_koi = koisets["train"] | koisets["val"] | koisets["test"]
        assert len(all_k & pilot_kics) == 0 and len(all_koi & pilot_kois) == 0
        pop_details[cfg] = {
            "splits": sp_info,
            "rejected_targets": [int(r["kepid"]) for r in rep["rejected_targets"]],
        }

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage_label": stage_label,
        "protocol_id": PROTOCOL_ID,
        "catalogue_sha256": cat_sha,
        "b1_hashes_verified": f"{len(b1_hashes)}/5",
        "b1_hashes": b1_hashes,
        "b2_verification": {
            "status": b2_rep["status"],
            "targets_verified": b2_rep["targets_verified"],
            "issues": len(b2_rep.get("issues", [])),
            "fits_on_disk": b2_fits_cnt,
            "npz_on_disk": b2_npz_cnt,
        },
        "v1_protected_verified": f"{len(v1_refs)}/23",
        "v1_mismatches": 0,
        "b3_files_on_disk": len(b3_files),
        "b3_tensor_label_meta_hashes_verified": f"{len(b3_tensor_hashes)}/27",
        "b3_extra_json_hashes_verified": f"{len(b3_extra_checked)}/7",
        "b3_tensor_hashes": b3_tensor_hashes,
        "b3_extra_json_hashes": b3_extra_checked,
        "population_and_splits": pop_details,
        "mandatory_cohort_facts": {
            "b2_acquired_targets": 300,
            "b3_usable_targets": 299,
            "b2_to_b3_ledger_note": (
                "Immutable B2 ledger marked all 300 targets 'included' with usable_windows=NaN prior to B3; "
                "KIC 7117003 subsequently yielded 0 usable windows in B3 and is excluded from the 299-target active cohort."
            ),
            "rejected_training_target": "KIC 7117003 (K03514.01, FALSE POSITIVE, P=428.32 d, internal_gap=3, left_edge_gap=1)",
            "multi_koi_fp_stars_all_in_train": [4150611, 5816811, 6307521, 7755741],
            "test_set_stars": "45 (23 CONFIRMED, 22 FALSE POSITIVE)",
            "single_koi_test_diagnostic_stars": "37 (15 CONFIRMED, 22 FALSE POSITIVE; exploratory only)",
            "label_provenance": "cumulative koi_disposition — unverified_cumulative_vs_dr25",
        },
    }


def _save_reliability_plot(
    cal_tgt: dict[str, Any],
    cal_win: dict[str, Any],
    title_prefix: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, cal, lbl in [
        (axes[0], cal_tgt, f"Target-level ({cal_tgt['n_bins_configured']} bins, n={cal_tgt['n_samples_total']})"),
        (axes[1], cal_win, f"Window-level ({cal_win['n_bins_configured']} bins, n={cal_win['n_samples_total']}, correlated)"),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1.2, label="Perfect calibration")
        confs = [b["mean_confidence"] for b in cal["bins"] if not b["skipped_empty"]]
        freqs = [b["observed_frequency"] for b in cal["bins"] if not b["skipped_empty"]]
        cnts = [b["n_samples"] for b in cal["bins"] if not b["skipped_empty"]]
        if confs:
            ax.plot(confs, freqs, "o-", color="#0ea5e9", lw=2, ms=6, label=f"ECE={cal['ece']:.4f} | Brier={cal['brier_score']:.4f}")
            for c, f, n in zip(confs, freqs, cnts):
                ax.annotate(f"n={n}", (c, f), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color="#334155")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive fraction")
        ax.set_title(lbl, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{title_prefix} — Reliability Diagram (Small-sample caveat: n=45 test stars)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _train_eval_cnn(
    arm_tag: str,
    config_name: str,
    input_mode: str,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    val_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    ckpt_path: Path,
    report_path: Path,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    set_reproducible_seed(seed)
    train_ds = LightCurveDataset(X_train, y_train)
    val_ds = LightCurveDataset(X_val, y_val)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=TRAIN_CFG["batch_size"], shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=TRAIN_CFG["batch_size"], shuffle=False)

    model = ExoplanetCNN1D(
        in_channels=int(X_train.shape[1]),
        seq_length=int(X_train.shape[2]),
        dropout=TRAIN_CFG["dropout"],
    ).to(device)
    param_counts = count_parameters(model)
    assert param_counts["total"] == 43681

    criterion = nn.BCEWithLogitsLoss()  # unweighted (pos_weight = 1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN_CFG["lr"], weight_decay=TRAIN_CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=TRAIN_CFG["lr_factor"], patience=TRAIN_CFG["lr_patience"], min_lr=TRAIN_CFG["min_lr"]
    )

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_epoch = 0
    epochs_no_imp = 0
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for epoch in range(1, TRAIN_CFG["epochs"] + 1):
        tr_loss, tr_m = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, threshold=PRIMARY_THRESHOLD)
        va_loss, va_m = run_epoch(model, val_loader, criterion, device, optimizer=None, threshold=PRIMARY_THRESHOLD)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(va_loss)
        history.append(
            {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": round(tr_loss, 6),
                "val_loss": round(va_loss, 6),
                "train_acc": round(tr_m["accuracy"], 6),
                "val_acc": round(va_m["accuracy"], 6),
            }
        )
        if va_loss < best_val_loss - 1e-8:
            best_val_loss = va_loss
            best_train_loss = tr_loss
            best_epoch = epoch
            epochs_no_imp = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "seed": seed,
                    "config_name": config_name,
                    "input_mode": input_mode,
                    "val_loss": va_loss,
                    "train_loss": tr_loss,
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

    # Load best validation checkpoint strictly for final val + test evaluation.
    best_model, _ = load_trained_cnn(ckpt_path, device)
    with torch.no_grad():
        val_probs = best_model.predict_proba(torch.from_numpy(X_val).to(device)).cpu().numpy().reshape(-1)
        test_probs = best_model.predict_proba(torch.from_numpy(X_test).to(device)).cpu().numpy().reshape(-1)

    return _finalize_run_outputs(
        arm_tag=arm_tag,
        model_name="ExoplanetCNN1D",
        config_name=config_name,
        input_mode=input_mode,
        seed=seed,
        y_val=y_val,
        val_probs=val_probs,
        val_meta=val_meta,
        y_test=y_test,
        test_probs=test_probs,
        test_meta=test_meta,
        report_path=report_path,
        extra_meta={
            "parameter_count": param_counts["total"],
            "pos_weight": 1.0,
            "device": str(device),
            "seeds_set": {"python": seed, "numpy": seed, "torch": seed, "dataloader_generator": seed},
            "best_epoch": best_epoch,
            "epochs_completed": len(history),
            "training_duration_seconds": elapsed_s,
            "best_train_loss": round(best_train_loss, 6),
            "best_val_loss": round(best_val_loss, 6),
            "checkpoint_path": str(ckpt_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "train_cfg": TRAIN_CFG,
            "history": history,
        },
    )


def _train_eval_logreg(
    arm_tag: str,
    config_name: str,
    input_mode: str,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    val_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    report_path: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    t0 = time.perf_counter()
    # Regenerate all 28 features directly from the active input tensor (including ch0-only!).
    F_tr = extract_baseline_features(X_train)
    F_va = extract_baseline_features(X_val)
    F_te = extract_baseline_features(X_test)
    assert F_tr.shape[1] == 28 and F_va.shape[1] == 28 and F_te.shape[1] == 28

    clf = make_pipeline(
        StandardScaler(),  # fitted strictly on training data only
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=seed),
    )
    clf.fit(F_tr, y_train)
    va_probs = clf.predict_proba(F_va)[:, 1]
    te_probs = clf.predict_proba(F_te)[:, 1]
    elapsed_s = round(time.perf_counter() - t0, 4)

    return _finalize_run_outputs(
        arm_tag=arm_tag,
        model_name="LogisticRegression",
        config_name=config_name,
        input_mode=input_mode,
        seed=seed,
        y_val=y_val,
        val_probs=va_probs,
        val_meta=val_meta,
        y_test=y_test,
        test_probs=te_probs,
        test_meta=test_meta,
        report_path=report_path,
        extra_meta={
            "n_features": int(F_tr.shape[1]),
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 1000,
            "scaler": "StandardScaler (fit on train only)",
            "determinism_note": "sklearn LogisticRegression(solver='lbfgs') is deterministic and ignores random_state; identical outputs across seeds are expected.",
            "training_duration_seconds": elapsed_s,
            "ch1_features_all_zero_std_in_train": bool(np.allclose(F_tr[:, 14:].std(axis=0), 0.0)),
        },
    )


def _finalize_run_outputs(
    arm_tag: str,
    model_name: str,
    config_name: str,
    input_mode: str,
    seed: int,
    y_val: np.ndarray,
    val_probs: np.ndarray,
    val_meta: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    test_meta: pd.DataFrame,
    report_path: Path,
    extra_meta: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    val_tgt_df = _aggregate_with_multiplicity(val_meta, val_probs, PRIMARY_THRESHOLD)
    val_tgt_m = _compute_metrics_full(val_tgt_df["label"].to_numpy(), val_tgt_df["mean_prob"].to_numpy())
    val_win_m = _compute_metrics_full(y_val, val_probs)

    test_win_df = test_meta.copy()
    test_win_df["pred_prob"] = test_probs
    test_win_df["pred_label"] = (test_probs >= PRIMARY_THRESHOLD).astype(int)
    test_tgt_df = _aggregate_with_multiplicity(test_meta, test_probs, PRIMARY_THRESHOLD)

    test_tgt_mean_m = _compute_metrics_full(test_tgt_df["label"].to_numpy(), test_tgt_df["mean_prob"].to_numpy())
    test_tgt_med_m = _compute_metrics_full(test_tgt_df["label"].to_numpy(), test_tgt_df["median_prob"].to_numpy())
    test_win_m = _compute_metrics_full(y_test, test_probs)

    # Exploratory single-KOI-only test diagnostic (n=37: 15 C, 22 FP).
    single_mask = (test_tgt_df["multiplicity_full_catalog"] == 1).to_numpy()
    single_df = test_tgt_df.loc[single_mask].reset_index(drop=True)
    test_single_m = _compute_metrics_full(single_df["label"].to_numpy(), single_df["mean_prob"].to_numpy())
    test_single_m["diagnostic_note"] = "EXPLORATORY small-sample single-KOI test diagnostic (n=37: 15C, 22FP)."

    # Save predictions
    win_pred_p = DIR_PRED / f"{arm_tag}_window_preds.csv"
    tgt_pred_p = DIR_PRED / f"{arm_tag}_target_preds.csv"
    test_win_df.to_csv(win_pred_p, index=False)
    test_tgt_df.to_csv(tgt_pred_p, index=False)

    # Calibration
    cal_tgt = _compute_ece_and_bins(test_tgt_df["label"].to_numpy(), test_tgt_df["mean_prob"].to_numpy(), TARGET_ECE_BINS)
    cal_win = _compute_ece_and_bins(y_test, test_probs, WINDOW_ECE_BINS)
    cal_obj = {
        "arm_tag": arm_tag,
        "model": model_name,
        "config_name": config_name,
        "input_mode": input_mode,
        "seed": seed,
        "target_level_5bins": cal_tgt,
        "window_level_10bins_correlated": cal_win,
    }
    (DIR_CAL / f"{arm_tag}_calibration.json").write_text(json.dumps(cal_obj, indent=2), encoding="utf-8")

    # Target-level cluster bootstrap
    boot_obj = _cluster_bootstrap_ci(test_tgt_df, test_win_df, PRIMARY_THRESHOLD, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED)
    (DIR_BOOT / f"{arm_tag}_bootstrap.json").write_text(json.dumps(boot_obj, indent=2), encoding="utf-8")

    rec: dict[str, Any] = {
        "arm_tag": arm_tag,
        "protocol_id": PROTOCOL_ID,
        "model": model_name,
        "config_name": config_name,
        "input_mode": input_mode,
        "seed": seed,
        "status": "ok",
        "threshold": PRIMARY_THRESHOLD,
        "window_pred_path": str(win_pred_p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "target_pred_path": str(tgt_pred_p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "val_window_metrics": val_win_m,
        "val_target_metrics_mean": val_tgt_m,
        "test_target_metrics_mean_primary": test_tgt_mean_m,
        "test_target_metrics_median_secondary": test_tgt_med_m,
        "test_window_metrics_correlated_secondary": test_win_m,
        "test_single_koi_exploratory_n37": test_single_m,
        "calibration_summary": {
            "target_ece_5bins": cal_tgt["ece"],
            "target_brier": cal_tgt["brier_score"],
            "target_log_loss": cal_tgt["log_loss"],
            "window_ece_10bins": cal_win["ece"],
            "window_brier": cal_win["brier_score"],
            "window_log_loss": cal_win["log_loss"],
        },
        "cluster_bootstrap_95_ci": boot_obj,
        **extra_meta,
    }
    report_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec, test_tgt_df, test_win_df


def _five_seed_stats(runs: list[dict[str, Any]], block_key: str) -> dict[str, Any]:
    metric_keys = (
        "accuracy", "precision", "recall", "f1", "specificity",
        "roc_auc", "pr_auc", "brier_score", "log_loss",
        "balanced_cohort_ppv", "balanced_cohort_npv",
        "prevalence_adjusted_ppv_3044", "prevalence_adjusted_npv_3044",
    )
    out: dict[str, Any] = {}
    for mk in metric_keys:
        vals = [r[block_key][mk] for r in runs if r[block_key].get(mk) is not None]
        if vals:
            out[mk] = {
                "mean": round(float(np.mean(vals)), 4),
                "std_ddof1": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
                "n_seeds": len(vals),
            }
        else:
            out[mk] = None
    return out


def _plot_confusion_matrices(records: dict[str, dict[str, Any]], out_path: Path) -> None:
    keys = [
        ("default_policyA | CNN s42", "primary_cnn_default_policyA_s42"),
        ("default_policyB | CNN s42", "primary_cnn_default_policyB_s42"),
        ("hard_policyB | CNN s42", "primary_cnn_hard_policyB_s42"),
        ("default_policyB (ch0) | CNN s42", "ch0_cnn_default_policyB_s42"),
        ("default_policyA | LogReg s42", "primary_logreg_default_policyA_s42"),
        ("default_policyB | LogReg s42", "primary_logreg_default_policyB_s42"),
        ("hard_policyB | LogReg s42", "primary_logreg_hard_policyB_s42"),
        ("default_policyB (ch0) | LogReg s42", "ch0_logreg_default_policyB_s42"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, (title, tag) in zip(axes.flat, keys):
        m = records[tag]["test_target_metrics_mean_primary"]
        cm = np.asarray(m["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=25)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred FP", "Pred C"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True FP", "True C"], fontsize=8)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if cm[i, j] > 13 else "#0f172a", fontweight="bold")
        ax.set_title(f"{title}\nAcc={m['accuracy']:.3f} | AUC={m['roc_auc']:.3f}", fontsize=9)
    fig.suptitle("Stage B4 — Target-Level Test Confusion Matrices (n=45 stars, seed 42, threshold=0.50)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_roc_pr(tgt_preds: dict[str, pd.DataFrame], out_path: Path) -> None:
    series = [
        ("PolA CNN s42", "primary_cnn_default_policyA_s42", "#0ea5e9", "-"),
        ("PolB CNN s42", "primary_cnn_default_policyB_s42", "#6366f1", "-"),
        ("HARD-B CNN s42", "primary_cnn_hard_policyB_s42", "#8b5cf6", "-"),
        ("PolB ch0 CNN s42", "ch0_cnn_default_policyB_s42", "#f97316", "--"),
        ("PolB LogReg s42", "primary_logreg_default_policyB_s42", "#10b981", "-."),
        ("HARD-B LogReg s42", "primary_logreg_hard_policyB_s42", "#ef4444", "-."),
        ("PolB ch0 LogReg s42", "ch0_logreg_default_policyB_s42", "#f59e0b", ":"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_roc, ax_pr = axes
    ax_roc.plot([0, 1], [0, 1], "--", color="#94a3b8", lw=1)
    for lbl, tag, col, ls in series:
        df = tgt_preds[tag]
        yt = df["label"].to_numpy()
        pt = df["mean_prob"].to_numpy()
        fpr, tpr, _ = roc_curve(yt, pt)
        prec, rec, _ = precision_recall_curve(yt, pt)
        ax_roc.plot(fpr, tpr, ls=ls, color=col, lw=1.8, label=f"{lbl} ({roc_auc_score(yt, pt):.3f})")
        ax_pr.plot(rec, prec, ls=ls, color=col, lw=1.8, label=f"{lbl} ({average_precision_score(yt, pt):.3f})")
    ax_roc.set_title("ROC Curves — Target Level (n=45, seed 42)")
    ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(alpha=0.3); ax_roc.legend(fontsize=7.5, loc="lower right")
    ax_pr.axhline(23 / 45, ls="--", color="#94a3b8", lw=1, label="Test prevalence (0.511)")
    ax_pr.set_title("Precision-Recall Curves — Target Level (n=45, seed 42)")
    ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision")
    ax_pr.grid(alpha=0.3); ax_pr.legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Stage B4 — Held-Out Test ROC & PR Curves (Representative Seed 42)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_five_seed_summary(five_seed_rows: list[dict[str, Any]], out_path: Path) -> None:
    labels = [r["group_label"] for r in five_seed_rows]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, metric, title in [
        (axes[0], "roc_auc", "Target-Level ROC-AUC (5-seed mean ± SD)"),
        (axes[1], "brier_score", "Target-Level Brier Score (lower is better)"),
    ]:
        means = [r["target_mean"][metric]["mean"] for r in five_seed_rows]
        stds = [r["target_mean"][metric]["std_ddof1"] for r in five_seed_rows]
        colors = ["#6366f1" if "CNN" in l else "#10b981" for l in labels]
        ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="#0f172a", lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        for i, m in enumerate(means):
            ax.text(i, m + max(stds[i], 0.005) + 0.008, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("Stage B4 — Five-Seed Mean ± SD Summary (n=45 test stars; separate from bootstrap CIs)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> int:
    # Prevent overwriting any previous B4 output directory.
    if OUT_ROOT.exists() and any(OUT_ROOT.rglob("*")):
        raise RuntimeError(f"Output directory is non-empty; refusing to overwrite: {OUT_ROOT}")

    for d in (
        DIR_PREFLIGHT, DIR_CKPT, DIR_PRIMARY_CNN, DIR_PRIMARY_LR, DIR_CH0,
        DIR_PRED, DIR_METRICS, DIR_CAL, DIR_BOOT, DIR_PLOTS, DIR_REPORTS,
    ):
        d.mkdir(parents=True, exist_ok=True)

    t_start_all = time.perf_counter()
    print("=" * 76, flush=True)
    print(f"STAGE B4 — TRACK B MODEL TRAINING & EVALUATION ({PROTOCOL_ID})", flush=True)
    print("=" * 76, flush=True)

    # Mandatory pre-training integrity check.
    pre_report = _verify_all_frozen_inputs("pre_training")
    (DIR_PREFLIGHT / "preflight_integrity_report.json").write_text(
        json.dumps(pre_report, indent=2), encoding="utf-8"
    )
    print("Preflight PASS: cat/B1(5)/B2(300,4832)/B3(34)/v1(23) all verified intact.", flush=True)

    device = torch.device("cpu")
    all_records: dict[str, dict[str, Any]] = {}
    all_tgt_preds: dict[str, pd.DataFrame] = {}
    all_win_preds: dict[str, pd.DataFrame] = {}
    master_rows: list[dict[str, Any]] = []
    five_seed_groups: dict[str, list[dict[str, Any]]] = {}

    def _register(group_key: str, rec: dict[str, Any], tdf: pd.DataFrame, wdf: pd.DataFrame) -> None:
        all_records[rec["arm_tag"]] = rec
        all_tgt_preds[rec["arm_tag"]] = tdf
        all_win_preds[rec["arm_tag"]] = wdf
        five_seed_groups.setdefault(group_key, []).append(rec)
        tm = rec["test_target_metrics_mean_primary"]
        sm = rec["test_single_koi_exploratory_n37"]
        wm = rec["test_window_metrics_correlated_secondary"]
        cal = rec["calibration_summary"]
        master_rows.append(
            {
                "arm_tag": rec["arm_tag"],
                "group": group_key,
                "model": rec["model"],
                "config_name": rec["config_name"],
                "input_mode": rec["input_mode"],
                "seed": rec["seed"],
                "tgt_acc": tm["accuracy"],
                "tgt_prec": tm["precision"],
                "tgt_rec": tm["recall"],
                "tgt_f1": tm["f1"],
                "tgt_spec": tm["specificity"],
                "tgt_roc_auc": tm["roc_auc"],
                "tgt_pr_auc": tm["pr_auc"],
                "tgt_brier": tm["brier_score"],
                "tgt_log_loss": tm["log_loss"],
                "tgt_ece_5": cal["target_ece_5bins"],
                "tgt_ppv_bal": tm["balanced_cohort_ppv"],
                "tgt_npv_bal": tm["balanced_cohort_npv"],
                "tgt_ppv_3044": tm["prevalence_adjusted_ppv_3044"],
                "tgt_npv_3044": tm["prevalence_adjusted_npv_3044"],
                "single37_roc_auc": sm["roc_auc"],
                "single37_pr_auc": sm["pr_auc"],
                "single37_f1": sm["f1"],
                "win_roc_auc_corr": wm["roc_auc"],
                "win_ece_10": cal["window_ece_10bins"],
                "best_epoch": rec.get("best_epoch"),
                "train_sec": rec.get("training_duration_seconds"),
            }
        )

    # ------------------------------------------------------------------
    # A. Primary 2-channel runs (30 runs)
    # ------------------------------------------------------------------
    run_counter = 0
    for cfg in CONFIGS:
        cd = B3_ROOT / cfg
        X_tr = np.load(cd / "X_train.npy")
        y_tr = np.load(cd / "y_train.npy")
        X_va = np.load(cd / "X_val.npy")
        y_va = np.load(cd / "y_val.npy")
        X_te = np.load(cd / "X_test.npy")
        y_te = np.load(cd / "y_test.npy")
        va_m = pd.read_csv(cd / "val_metadata.csv")
        te_m = pd.read_csv(cd / "test_metadata.csv")

        for seed in SEEDS:
            run_counter += 1
            tag = f"primary_cnn_{cfg}_s{seed}"
            rec, tdf, wdf = _train_eval_cnn(
                tag, cfg, "ch0_ch1", seed,
                X_tr, y_tr, X_va, y_va, X_te, y_te, va_m, te_m,
                DIR_CKPT / f"{tag}.pt",
                DIR_PRIMARY_CNN / f"{tag}.json",
                device,
            )
            _register(f"primary_cnn|{cfg}", rec, tdf, wdf)
            tm = rec["test_target_metrics_mean_primary"]
            print(
                f"[{run_counter:>2}/40] {tag:<36} ep={rec['best_epoch']:>2}/{rec['epochs_completed']:<2} "
                f"t={rec['training_duration_seconds']:>5.1f}s | AUC={tm['roc_auc']:.4f} PR={tm['pr_auc']:.4f} "
                f"F1={tm['f1']:.4f} Brier={tm['brier_score']:.4f} ECE={rec['calibration_summary']['target_ece_5bins']:.4f}",
                flush=True,
            )

        for seed in SEEDS:
            run_counter += 1
            tag = f"primary_logreg_{cfg}_s{seed}"
            rec, tdf, wdf = _train_eval_logreg(
                tag, cfg, "ch0_ch1", seed,
                X_tr, y_tr, X_va, y_va, X_te, y_te, va_m, te_m,
                DIR_PRIMARY_LR / f"{tag}.json",
            )
            _register(f"primary_logreg|{cfg}", rec, tdf, wdf)
            tm = rec["test_target_metrics_mean_primary"]
            if seed == SEEDS[0]:
                print(
                    f"[{run_counter:>2}/40] {tag:<36} (lbfgs deterministic) | AUC={tm['roc_auc']:.4f} "
                    f"PR={tm['pr_auc']:.4f} F1={tm['f1']:.4f} Brier={tm['brier_score']:.4f} "
                    f"ECE={rec['calibration_summary']['target_ece_5bins']:.4f}",
                    flush=True,
                )

    # ------------------------------------------------------------------
    # B. Channel-0-only ablation (Option 1: default_policyB, 10 runs)
    # ------------------------------------------------------------------
    cd_b = B3_ROOT / ABLATION_CONFIG
    X_tr_c0 = np.load(cd_b / "X_train.npy").copy(); X_tr_c0[:, 1, :] = 0.0
    X_va_c0 = np.load(cd_b / "X_val.npy").copy();   X_va_c0[:, 1, :] = 0.0
    X_te_c0 = np.load(cd_b / "X_test.npy").copy();  X_te_c0[:, 1, :] = 0.0
    y_tr_b = np.load(cd_b / "y_train.npy")
    y_va_b = np.load(cd_b / "y_val.npy")
    y_te_b = np.load(cd_b / "y_test.npy")
    va_m_b = pd.read_csv(cd_b / "val_metadata.csv")
    te_m_b = pd.read_csv(cd_b / "test_metadata.csv")

    assert float(np.max(np.abs(X_tr_c0[:, 1, :]))) == 0.0
    assert float(np.max(np.abs(X_va_c0[:, 1, :]))) == 0.0
    assert float(np.max(np.abs(X_te_c0[:, 1, :]))) == 0.0

    for seed in SEEDS:
        run_counter += 1
        tag = f"ch0_cnn_{ABLATION_CONFIG}_s{seed}"
        rec, tdf, wdf = _train_eval_cnn(
            tag, ABLATION_CONFIG, "ch0_only_ch1_zeroed", seed,
            X_tr_c0, y_tr_b, X_va_c0, y_va_b, X_te_c0, y_te_b, va_m_b, te_m_b,
            DIR_CKPT / f"{tag}.pt",
            DIR_CH0 / f"{tag}.json",
            device,
        )
        _register(f"ch0_cnn|{ABLATION_CONFIG}", rec, tdf, wdf)
        tm = rec["test_target_metrics_mean_primary"]
        print(
            f"[{run_counter:>2}/40] {tag:<36} ep={rec['best_epoch']:>2}/{rec['epochs_completed']:<2} "
            f"t={rec['training_duration_seconds']:>5.1f}s | AUC={tm['roc_auc']:.4f} PR={tm['pr_auc']:.4f} "
            f"F1={tm['f1']:.4f} Brier={tm['brier_score']:.4f} ECE={rec['calibration_summary']['target_ece_5bins']:.4f}",
            flush=True,
        )

    for seed in SEEDS:
        run_counter += 1
        tag = f"ch0_logreg_{ABLATION_CONFIG}_s{seed}"
        rec, tdf, wdf = _train_eval_logreg(
            tag, ABLATION_CONFIG, "ch0_only_ch1_zeroed", seed,
            X_tr_c0, y_tr_b, X_va_c0, y_va_b, X_te_c0, y_te_b, va_m_b, te_m_b,
            DIR_CH0 / f"{tag}.json",
        )
        _register(f"ch0_logreg|{ABLATION_CONFIG}", rec, tdf, wdf)
        tm = rec["test_target_metrics_mean_primary"]
        if seed == SEEDS[0]:
            print(
                f"[{run_counter:>2}/40] {tag:<36} (lbfgs deterministic) | AUC={tm['roc_auc']:.4f} "
                f"PR={tm['pr_auc']:.4f} F1={tm['f1']:.4f} Brier={tm['brier_score']:.4f} "
                f"ECE={rec['calibration_summary']['target_ece_5bins']:.4f}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Aggregate summaries, ablation comparison, bootstrap & calibration
    # ------------------------------------------------------------------
    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(DIR_METRICS / "master_metrics_all_40_runs.csv", index=False)

    five_seed_rows: list[dict[str, Any]] = []
    label_map = {
        "primary_cnn|default_policyA": "PolA CNN",
        "primary_logreg|default_policyA": "PolA LogReg",
        "primary_cnn|default_policyB": "PolB CNN",
        "primary_logreg|default_policyB": "PolB LogReg",
        "primary_cnn|hard_policyB": "HARD-B CNN",
        "primary_logreg|hard_policyB": "HARD-B LogReg",
        "ch0_cnn|default_policyB": "PolB ch0 CNN",
        "ch0_logreg|default_policyB": "PolB ch0 LogReg",
    }
    for gk, runs in five_seed_groups.items():
        five_seed_rows.append(
            {
                "group": gk,
                "group_label": label_map[gk],
                "n_seeds": len(runs),
                "target_mean": _five_seed_stats(runs, "test_target_metrics_mean_primary"),
                "target_median": _five_seed_stats(runs, "test_target_metrics_median_secondary"),
                "window_correlated": _five_seed_stats(runs, "test_window_metrics_correlated_secondary"),
                "single_koi_exploratory_n37": _five_seed_stats(runs, "test_single_koi_exploratory_n37"),
                "ece_target_5bins_mean": round(float(np.mean([r["calibration_summary"]["target_ece_5bins"] for r in runs])), 4),
                "ece_target_5bins_std": round(float(np.std([r["calibration_summary"]["target_ece_5bins"] for r in runs], ddof=1)), 4),
                "ece_window_10bins_mean": round(float(np.mean([r["calibration_summary"]["window_ece_10bins"] for r in runs])), 4),
            }
        )

    five_seed_obj = {
        "protocol_id": PROTOCOL_ID,
        "separation_note": (
            "Five-seed mean ± SD captures training-seed variance ONLY and is intentionally reported "
            "separately from per-seed KIC cluster-bootstrap 95% CIs (which are conditional on one seed "
            "and capture finite test-star sampling uncertainty)."
        ),
        "groups": five_seed_rows,
    }
    (DIR_METRICS / "five_seed_summary.json").write_text(json.dumps(five_seed_obj, indent=2), encoding="utf-8")

    # Channel-0 ablation comparison
    def _grp(k: str) -> dict[str, Any]:
        return next(x for x in five_seed_rows if x["group"] == k)

    ablation_cmp = {
        "protocol_id": PROTOCOL_ID,
        "ablation_scope": "Option 1 — default_policyB only (in-memory X[:, 1, :] = 0.0; stored B3 tensors unmodified)",
        "cnn_ch0_ch1": _grp("primary_cnn|default_policyB")["target_mean"],
        "cnn_ch0_only": _grp("ch0_cnn|default_policyB")["target_mean"],
        "cnn_delta_roc_auc_mean": round(
            _grp("ch0_cnn|default_policyB")["target_mean"]["roc_auc"]["mean"]
            - _grp("primary_cnn|default_policyB")["target_mean"]["roc_auc"]["mean"], 4
        ),
        "logreg_ch0_ch1": _grp("primary_logreg|default_policyB")["target_mean"],
        "logreg_ch0_only": _grp("ch0_logreg|default_policyB")["target_mean"],
        "logreg_delta_roc_auc_mean": round(
            _grp("ch0_logreg|default_policyB")["target_mean"]["roc_auc"]["mean"]
            - _grp("primary_logreg|default_policyB")["target_mean"]["roc_auc"]["mean"], 4
        ),
        "note": "Evaluates how much discrimination relies on channel 1 (log-depth amplitude) vs. channel 0 (normalized transit shape).",
    }
    (DIR_METRICS / "ch0_ablation_comparison.json").write_text(json.dumps(ablation_cmp, indent=2), encoding="utf-8")

    # Bootstrap summary (seed 42 representative conditional CIs across all 8 groups)
    boot_summary = {
        "protocol_id": PROTOCOL_ID,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_replicates": BOOTSTRAP_REPLICATES,
        "seed42_conditional_cis": {
            gk: all_records[runs[0]["arm_tag"]]["cluster_bootstrap_95_ci"]
            for gk, runs in five_seed_groups.items()
        },
    }
    (DIR_BOOT / "bootstrap_ci_summary.json").write_text(json.dumps(boot_summary, indent=2), encoding="utf-8")

    # Calibration plots (representative seed 42 for key groups)
    for tag, title in [
        ("primary_cnn_default_policyA_s42", "PolA CNN (s42)"),
        ("primary_cnn_default_policyB_s42", "PolB CNN (s42)"),
        ("primary_cnn_hard_policyB_s42", "HARD-B CNN (s42)"),
        ("ch0_cnn_default_policyB_s42", "PolB ch0-only CNN (s42)"),
        ("primary_logreg_default_policyB_s42", "PolB LogReg (s42)"),
        ("primary_logreg_hard_policyB_s42", "HARD-B LogReg (s42)"),
        ("ch0_logreg_default_policyB_s42", "PolB ch0-only LogReg (s42)"),
    ]:
        cal_obj = json.loads((DIR_CAL / f"{tag}_calibration.json").read_text(encoding="utf-8"))
        _save_reliability_plot(
            cal_obj["target_level_5bins"],
            cal_obj["window_level_10bins_correlated"],
            title,
            DIR_PLOTS / f"reliability_{tag}.png",
        )

    _plot_confusion_matrices(all_records, DIR_PLOTS / "confusion_matrices_seed42.png")
    _plot_roc_pr(all_tgt_preds, DIR_PLOTS / "roc_pr_curves_seed42.png")
    _plot_five_seed_summary(five_seed_rows, DIR_PLOTS / "five_seed_summary_comparison.png")

    # Master JSON
    master_json = {
        "protocol_id": PROTOCOL_ID,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runs": len(all_records),
        "total_duration_seconds": round(time.perf_counter() - t_start_all, 2),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "device": "cpu",
        },
        "five_seed_summary_ref": "data/evaluation_v2/trackB/stageB4/metrics/five_seed_summary.json",
        "runs": {k: {rk: rv for rk, rv in v.items() if rk != "history"} for k, v in all_records.items()},
    }
    (DIR_METRICS / "master_metrics_summary.json").write_text(json.dumps(master_json, indent=2), encoding="utf-8")

    # Post-run integrity check + leakage/reproducibility report
    post_report = _verify_all_frozen_inputs("post_training")
    lr_det_checks = {}
    for gk in ("primary_logreg|default_policyA", "primary_logreg|default_policyB", "primary_logreg|hard_policyB", "ch0_logreg|default_policyB"):
        aucs = [r["test_target_metrics_mean_primary"]["roc_auc"] for r in five_seed_groups[gk]]
        lr_det_checks[gk] = {"all_5_seeds_identical_roc_auc": len(set(aucs)) == 1, "values": aucs}

    leak_rep = {
        "protocol_id": PROTOCOL_ID,
        "test_set_firewall_verified": True,
        "test_set_used_for": "final evaluation of saved validation-selected checkpoints and train-fitted pipelines ONLY",
        "scaler_fit_on_train_only": True,
        "ch0_ablation_b3_tensors_modified": False,
        "ch0_ablation_lr_features_regenerated_from_ch0_only": True,
        "logreg_lbfgs_determinism_check": lr_det_checks,
        "pre_vs_post_hashes_identical": (
            pre_report["catalogue_sha256"] == post_report["catalogue_sha256"]
            and pre_report["b1_hashes"] == post_report["b1_hashes"]
            and pre_report["b3_tensor_hashes"] == post_report["b3_tensor_hashes"]
            and pre_report["b3_extra_json_hashes"] == post_report["b3_extra_json_hashes"]
            and post_report["v1_mismatches"] == 0
        ),
        "post_training_verification": post_report,
        "cohort_and_provenance_caveats": pre_report["mandatory_cohort_facts"],
    }
    (DIR_REPORTS / "leakage_and_reproducibility_report.json").write_text(
        json.dumps(leak_rep, indent=2), encoding="utf-8"
    )

    total_files = sum(1 for p in OUT_ROOT.rglob("*") if p.is_file())
    print("-" * 76, flush=True)
    print(f"STAGE B4 COMPLETE: {len(all_records)}/40 runs finished in {master_json['total_duration_seconds']:.1f}s | {total_files} output files written.", flush=True)
    print(f"All catalogue / B1 / B2 / B3 / v1 protected hashes verified intact post-run.", flush=True)
    print("=" * 76, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
