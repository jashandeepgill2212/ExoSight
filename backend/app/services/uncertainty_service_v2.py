"""Read-only 5-seed Prediction Uncertainty Engine (frozen Track B checkpoints).

Strict scientific safeguards:
  - Homogeneous 5-seed ensembles ONLY (never mixes Policy A, Policy B, HARD Policy B,
    or ch0-only checkpoints into one ensemble).
  - Seeds: 42, 123, 2024, 3407, 7777.
  - NO MC Dropout in Phase 3.
  - NO temperature scaling or test-set calibration fitting.
  - Lazy per-group model caching so checkpoints are never reloaded on every request.
  - Seed-42 saved-prediction verification by exact float32 window hash lookup against
    frozen Stage B3 X_test.npy arrays (labels unmatched inputs as 'new_inference').
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from backend.app.config import DEFAULT_THRESHOLD, PROJECT_ROOT
from backend.app.services.prediction_service import (
    InvalidPredictionInputError,
    _validate_and_stack_windows,
)
from backend.app.services.xai_service_v2 import CheckpointUnavailableError
from ml.models.checkpoint_loader import load_trained_cnn
from ml.models.cnn_1d import count_parameters

TRACKB_CKPT_DIR = PROJECT_ROOT / "data" / "evaluation_v2" / "trackB" / "stageB4" / "checkpoints"
TRACKB_PRED_DIR = PROJECT_ROOT / "data" / "evaluation_v2" / "trackB" / "stageB4" / "predictions"
TRACKB_PROC_DIR = PROJECT_ROOT / "data" / "processed_v2" / "trackB"
ENSEMBLE_SEEDS = (42, 123, 2024, 3407, 7777)

ENSEMBLE_GROUPS: dict[str, dict[str, str]] = {
    "default_policyA": {
        "label": "default_policyA (ch0+ch1, control)",
        "proc_cfg": "default_policyA",
        "cnn_prefix": "primary_cnn_default_policyA",
        "lr_prefix": "primary_logreg_default_policyA",
        "input_mode": "ch0_ch1",
    },
    "default_policyB": {
        "label": "default_policyB (ch0+ch1, primary)",
        "proc_cfg": "default_policyB",
        "cnn_prefix": "primary_cnn_default_policyB",
        "lr_prefix": "primary_logreg_default_policyB",
        "input_mode": "ch0_ch1",
    },
    "hard_policyB": {
        "label": "hard_policyB (ch0+ch1, exploratory)",
        "proc_cfg": "hard_policyB",
        "cnn_prefix": "primary_cnn_hard_policyB",
        "lr_prefix": "primary_logreg_hard_policyB",
        "input_mode": "ch0_ch1",
    },
    "ch0_default_policyB": {
        "label": "default_policyB (ch0-only ablation)",
        "proc_cfg": "default_policyB",
        "cnn_prefix": "ch0_cnn_default_policyB",
        "lr_prefix": "ch0_logreg_default_policyB",
        "input_mode": "ch0_only_ch1_zeroed",
    },
}

UNCERTAINTY_DISTINCTION = (
    "Five-seed disagreement measures variability across trained initializations on the SAME "
    "frozen cohort (not five independent datasets). It is NOT a calibrated probability of "
    "prediction error and NOT a confidence interval for planet existence. CNN/Logistic Regression "
    "disagreement is an investigative diagnostic signal, not a voting mechanism."
)


class UncertaintyServiceV2:
    """Lazy-cached homogeneous 5-seed ensemble inference & saved-prediction verifier."""

    def __init__(
        self,
        ckpt_dir: Path = TRACKB_CKPT_DIR,
        pred_dir: Path = TRACKB_PRED_DIR,
        proc_dir: Path = TRACKB_PROC_DIR,
        max_cached_groups: Optional[int] = None,
    ) -> None:
        self.ckpt_dir = ckpt_dir
        self.pred_dir = pred_dir
        self.proc_dir = proc_dir
        self.max_cached_groups = (
            max(1, int(max_cached_groups)) if max_cached_groups is not None else None
        )
        self._ensemble_cache: OrderedDict[str, list[tuple[int, torch.nn.Module, str]]] = OrderedDict()
        self._saved_index_cache: dict[str, dict[str, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _get_ensemble(self, ensemble_group: str) -> list[tuple[int, torch.nn.Module, str]]:
        with self._lock:
            if ensemble_group in self._ensemble_cache:
                self._ensemble_cache.move_to_end(ensemble_group)
                return self._ensemble_cache[ensemble_group]

        spec = ENSEMBLE_GROUPS[ensemble_group]
        loaded: list[tuple[int, torch.nn.Module, str]] = []
        for seed in ENSEMBLE_SEEDS:
            ckpt_path = self.ckpt_dir / f"{spec['cnn_prefix']}_s{seed}.pt"
            if not ckpt_path.exists():
                raise CheckpointUnavailableError(
                    f"Missing checkpoint for ensemble '{ensemble_group}' seed {seed}."
                )
            try:
                model, _ = load_trained_cnn(ckpt_path, torch.device("cpu"))
                if count_parameters(model)["total"] != 43681:
                    raise CheckpointUnavailableError(f"Unexpected param count in '{ckpt_path.name}'.")
                model.eval()
                loaded.append((seed, model, ckpt_path.name))
            except CheckpointUnavailableError:
                raise
            except Exception as exc:
                raise CheckpointUnavailableError(
                    f"Corrupted or unreadable checkpoint for '{ensemble_group}' seed {seed}."
                ) from exc

        with self._lock:
            if (
                self.max_cached_groups is not None
                and ensemble_group not in self._ensemble_cache
                and len(self._ensemble_cache) >= self.max_cached_groups
            ):
                self._ensemble_cache.popitem(last=False)
            self._ensemble_cache[ensemble_group] = loaded
        return loaded

    def _get_saved_test_index(self, ensemble_group: str) -> dict[str, dict[str, Any]]:
        """Map float32 byte SHA-256 of frozen B3 X_test windows -> saved B4 CNN/LR probs."""
        with self._lock:
            if ensemble_group in self._saved_index_cache:
                return self._saved_index_cache[ensemble_group]

        spec = ENSEMBLE_GROUPS[ensemble_group]
        x_path = self.proc_dir / spec["proc_cfg"] / "X_test.npy"
        cnn_csv = self.pred_dir / f"{spec['cnn_prefix']}_s42_window_preds.csv"
        lr_csv = self.pred_dir / f"{spec['lr_prefix']}_s42_window_preds.csv"

        index: dict[str, dict[str, Any]] = {}
        if x_path.exists() and cnn_csv.exists():
            X_te = np.load(x_path).astype(np.float32, copy=False)
            if spec["input_mode"] == "ch0_only_ch1_zeroed":
                X_te = X_te.copy()
                X_te[:, 1, :] = 0.0
            cdf = pd.read_csv(cnn_csv)
            ldf = pd.read_csv(lr_csv) if lr_csv.exists() else None
            if len(X_te) == len(cdf):
                for i in range(len(X_te)):
                    h = hashlib.sha256(X_te[i].tobytes()).hexdigest()
                    index[h] = {
                        "test_index": int(i),
                        "kepid": int(cdf.loc[i, "kepid"]),
                        "kepoi_name": str(cdf.loc[i, "kepoi_name"]),
                        "koi_disposition": str(cdf.loc[i, "koi_disposition"]),
                        "epoch_index": int(cdf.loc[i, "epoch_index"]),
                        "seed42_saved_cnn_prob": float(cdf.loc[i, "pred_prob"]),
                        "saved_logreg_prob": float(ldf.loc[i, "pred_prob"]) if ldf is not None else None,
                    }
        with self._lock:
            self._saved_index_cache[ensemble_group] = index
        return index

    def list_sample_windows(self, ensemble_group: str = "default_policyB", limit: int = 16) -> dict[str, Any]:
        if ensemble_group not in ENSEMBLE_GROUPS:
            raise InvalidPredictionInputError(
                f"Invalid ensemble_group '{ensemble_group}'. Allowed: {sorted(ENSEMBLE_GROUPS)}."
            )
        spec = ENSEMBLE_GROUPS[ensemble_group]
        cnn_csv = self.pred_dir / f"{spec['cnn_prefix']}_s42_window_preds.csv"
        if not cnn_csv.exists():
            raise CheckpointUnavailableError(f"Saved prediction CSV unavailable for '{ensemble_group}'.")
        df = pd.read_csv(cnn_csv)
        # Pick diverse stars (first window per unique star, interleaved C and FP).
        firsts = df.drop_duplicates("kepid").copy()
        c_rows = firsts.loc[firsts["label"] == 1].head(limit // 2)
        fp_rows = firsts.loc[firsts["label"] == 0].head(limit - len(c_rows))
        picked = pd.concat([c_rows, fp_rows]).sort_index()
        return {
            "ensemble_group": ensemble_group,
            "input_mode": spec["input_mode"],
            "items": [
                {
                    "test_index": int(idx),
                    "kepid": int(r["kepid"]),
                    "kepoi_name": str(r["kepoi_name"]),
                    "koi_disposition": str(r["koi_disposition"]),
                    "epoch_index": int(r["epoch_index"]),
                    "seed42_saved_prob": round(float(r["pred_prob"]), 6),
                }
                for idx, r in picked.iterrows()
            ],
        }

    def get_sample_window(self, ensemble_group: str, test_index: int) -> dict[str, Any]:
        if ensemble_group not in ENSEMBLE_GROUPS:
            raise InvalidPredictionInputError(
                f"Invalid ensemble_group '{ensemble_group}'. Allowed: {sorted(ENSEMBLE_GROUPS)}."
            )
        spec = ENSEMBLE_GROUPS[ensemble_group]
        x_path = self.proc_dir / spec["proc_cfg"] / "X_test.npy"
        m_path = self.proc_dir / spec["proc_cfg"] / "test_metadata.csv"
        if not x_path.exists() or not m_path.exists():
            raise CheckpointUnavailableError(f"Frozen B3 test arrays unavailable for '{spec['proc_cfg']}'.")
        X_te = np.load(x_path).astype(np.float32)
        if test_index < 0 or test_index >= len(X_te):
            raise InvalidPredictionInputError(f"test_index must be in [0, {len(X_te) - 1}].")
        win = X_te[test_index].copy()
        if spec["input_mode"] == "ch0_only_ch1_zeroed":
            win[1, :] = 0.0
        mdf = pd.read_csv(m_path).iloc[test_index]
        return {
            "ensemble_group": ensemble_group,
            "input_mode": spec["input_mode"],
            "test_index": int(test_index),
            "kepid": int(mdf["kepid"]),
            "kepoi_name": str(mdf["kepoi_name"]),
            "koi_disposition": str(mdf["koi_disposition"]),
            "epoch_index": int(mdf["epoch_index"]),
            "window": [[float(v) for v in win[0]], [float(v) for v in win[1]]],
        }

    def predict_uncertainty(
        self,
        window: list[list[float]],
        ensemble_group: str = "default_policyB",
    ) -> dict[str, Any]:
        if ensemble_group not in ENSEMBLE_GROUPS:
            raise InvalidPredictionInputError(
                f"Invalid ensemble_group '{ensemble_group}'. Allowed: {sorted(ENSEMBLE_GROUPS)}."
            )
        stacked, _ = _validate_and_stack_windows(window=window, windows=None)
        x_np = stacked[0].copy()  # (2, 101) float32
        spec = ENSEMBLE_GROUPS[ensemble_group]
        if spec["input_mode"] == "ch0_only_ch1_zeroed":
            x_np[1, :] = 0.0

        ensemble = self._get_ensemble(ensemble_group)
        x_t = torch.from_numpy(x_np).unsqueeze(0)

        per_seed: list[dict[str, Any]] = []
        probs: list[float] = []
        with torch.inference_mode():
            for seed, model, ckpt_name in ensemble:
                p = float(np.clip(model.predict_proba(x_t).item(), 0.0, 1.0))
                lbl = 1 if p >= DEFAULT_THRESHOLD else 0
                probs.append(p)
                per_seed.append(
                    {
                        "seed": int(seed),
                        "checkpoint_name": ckpt_name,
                        "probability_positive": round(p, 6),
                        "probability_negative": round(1.0 - p, 6),
                        "predicted_class": "CONFIRMED" if lbl == 1 else "FALSE POSITIVE",
                        "predicted_label": lbl,
                    }
                )

        p_arr = np.asarray(probs, dtype=np.float64)
        mean_p = float(np.mean(p_arr))
        std_p = float(np.std(p_arr, ddof=1)) if len(p_arr) > 1 else 0.0
        min_p = float(np.min(p_arr))
        max_p = float(np.max(p_arr))
        votes_pos = int(sum(1 for x in per_seed if x["predicted_label"] == 1))
        votes_neg = len(per_seed) - votes_pos
        maj_class = "CONFIRMED" if votes_pos >= votes_neg else "FALSE POSITIVE"
        stability = max(votes_pos, votes_neg) / len(per_seed)

        # Saved prediction exact reproduction & CNN vs. LogReg diagnostic.
        x_hash = hashlib.sha256(x_np.astype(np.float32).tobytes()).hexdigest()
        saved_hit = self._get_saved_test_index(ensemble_group).get(x_hash)
        seed42_prob = next(x["probability_positive"] for x in per_seed if x["seed"] == 42)
        if saved_hit is not None:
            saved_p = saved_hit["seed42_saved_cnn_prob"]
            lr_p = saved_hit["saved_logreg_prob"]
            lr_class = ("CONFIRMED" if lr_p >= DEFAULT_THRESHOLD else "FALSE POSITIVE") if lr_p is not None else None
            verification = {
                "match_mode": "exact_saved_test_window_reproduction",
                "kepid": saved_hit["kepid"],
                "kepoi_name": saved_hit["kepoi_name"],
                "koi_disposition_archive": saved_hit["koi_disposition"],
                "epoch_index": saved_hit["epoch_index"],
                "seed42_saved_cnn_prob": round(saved_p, 6),
                "seed42_live_cnn_prob": seed42_prob,
                "seed42_abs_diff": float(f"{abs(seed42_prob - saved_p):.3e}"),
                "matches_within_1e5": abs(seed42_prob - saved_p) <= 1e-5,
            }
            logreg_diag: Optional[dict[str, Any]] = (
                {
                    "available": True,
                    "saved_logreg_prob": round(lr_p, 6),
                    "logreg_predicted_class": lr_class,
                    "cnn_mean_minus_logreg": round(mean_p - lr_p, 6),
                    "abs_disagreement": round(abs(mean_p - lr_p), 6),
                    "class_disagreement": lr_class != maj_class,
                    "note": "Diagnostic comparison against frozen deterministic Stage B4 Logistic Regression (not a voting mechanism).",
                }
                if lr_p is not None
                else None
            )
        else:
            verification = {
                "match_mode": "new_inference",
                "note": "Submitted window does not match any frozen Stage B3 Track B test window; reported as new inference.",
            }
            logreg_diag = {
                "available": False,
                "note": "Saved Stage B4 Logistic Regression predictions exist only for frozen Track B test windows.",
            }

        return {
            "ensemble_group": ensemble_group,
            "ensemble_label": spec["label"],
            "input_mode": spec["input_mode"],
            "ch1_zeroed_in_memory": spec["input_mode"] == "ch0_only_ch1_zeroed",
            "seeds": list(ENSEMBLE_SEEDS),
            "threshold": DEFAULT_THRESHOLD,
            "per_seed_predictions": per_seed,
            "summary": {
                "mean_probability": round(mean_p, 6),
                "std_probability_ddof1": round(std_p, 6),
                "min_probability": round(min_p, 6),
                "max_probability": round(max_p, 6),
                "range_probability": round(max_p - min_p, 6),
                "votes_confirmed": votes_pos,
                "votes_false_positive": votes_neg,
                "majority_class": maj_class,
                "is_unanimous": votes_pos == 0 or votes_neg == 0,
                "classification_stability": round(stability, 4),
            },
            "saved_prediction_verification": verification,
            "cnn_vs_logreg_diagnostic": logreg_diag,
            "cached_ensemble_groups": len(self._ensemble_cache),
            "scientific_distinction": UNCERTAINTY_DISTINCTION,
        }
