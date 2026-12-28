"""Read-only Explainable AI (XAI) service using pure native PyTorch.

Implements three local sensitivity methods for ExoplanetCNN1D (43,681 params,
input shape (2, 101)) without external packages (no captum/shap):
  - Integrated Gradients (IG) with zero baseline + completeness & convergence checks
  - Input x Gradient (signed & absolute)
  - Sliding-window Occlusion (contiguous perturbation with zero baseline replacement)

Strict safeguards:
  - Frozen checkpoints are loaded read-only with all weights frozen (requires_grad=False).
  - Gradients are computed strictly with respect to a detached clone of the input.
  - Model weights and original predictions are never modified.
  - Bounded OrderedDict model cache avoids loading checkpoints on every request.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from backend.app.config import DEFAULT_CHECKPOINT_PATH, DEFAULT_THRESHOLD, PROJECT_ROOT
from backend.app.services.prediction_service import (
    InvalidPredictionInputError,
    _validate_and_stack_windows,
)
from ml.models.checkpoint_loader import load_trained_cnn
from ml.models.cnn_1d import count_parameters

TRACKB_CKPT_DIR = PROJECT_ROOT / "data" / "evaluation_v2" / "trackB" / "stageB4" / "checkpoints"
ALLOWED_SEEDS = (42, 123, 2024, 3407, 7777)
ALLOWED_METHODS = ("all", "integrated_gradients", "input_x_gradient", "occlusion")

# Exact group mapping — NEVER mixes policies or ch0-only with 2-channel.
MODEL_GROUP_SPECS: dict[str, dict[str, Any]] = {
    "v1_pilot": {
        "label": "Frozen v1 Pilot CNN (99 targets)",
        "prefix": None,
        "input_mode": "ch0_ch1",
        "config_name": "v1_pilot",
    },
    "default_policyA": {
        "label": "Track B — default_policyA (ch0+ch1)",
        "prefix": "primary_cnn_default_policyA",
        "input_mode": "ch0_ch1",
        "config_name": "default_policyA",
    },
    "default_policyB": {
        "label": "Track B — default_policyB (ch0+ch1, primary)",
        "prefix": "primary_cnn_default_policyB",
        "input_mode": "ch0_ch1",
        "config_name": "default_policyB",
    },
    "hard_policyB": {
        "label": "Track B — hard_policyB (ch0+ch1, exploratory)",
        "prefix": "primary_cnn_hard_policyB",
        "input_mode": "ch0_ch1",
        "config_name": "hard_policyB",
    },
    "ch0_default_policyB": {
        "label": "Track B — default_policyB (ch0-only ablation)",
        "prefix": "ch0_cnn_default_policyB",
        "input_mode": "ch0_only_ch1_zeroed",
        "config_name": "default_policyB",
    },
}

ATTRIBUTION_DISCLAIMER = (
    "Attribution describes model sensitivity to input features. It does not establish "
    "physical transit causality, prove an exoplanet exists, or establish why a target "
    "received its classification."
)


class CheckpointUnavailableError(RuntimeError):
    """Raised when a requested frozen checkpoint is missing or invalid."""


def _freeze_for_xai(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def compute_integrated_gradients(
    model: torch.nn.Module,
    x_np: np.ndarray,
    steps: int = 128,
    baseline_value: float = 0.0,
) -> dict[str, Any]:
    """Compute midpoint-rule Integrated Gradients on the raw logit."""
    x_t = torch.from_numpy(x_np.astype(np.float32, copy=True)).unsqueeze(0)  # (1, 2, 101)
    base_t = torch.full_like(x_t, float(baseline_value))

    with torch.no_grad():
        fx = float(model(x_t).item())
        fb = float(model(base_t).item())
    target_delta = fx - fb

    # Midpoint rule avoids the alpha=0 ReLU corner singularity at zero baseline.
    alphas = (np.arange(steps, dtype=np.float32) + 0.5) / float(steps)
    batch_interp = torch.cat([base_t + float(a) * (x_t - base_t) for a in alphas], dim=0)
    batch_interp.requires_grad_(True)
    logits = model(batch_interp).sum()
    grads = torch.autograd.grad(logits, batch_interp)[0]  # (steps, 2, 101)

    mean_grad = grads.mean(dim=0, keepdim=True)
    ig = ((x_t - base_t) * mean_grad).detach().cpu().numpy()[0]  # (2, 101)

    attr_sum = float(ig.sum())
    comp_err = abs(attr_sum - target_delta)
    rel_err = comp_err / max(abs(target_delta), 1e-6)
    return {
        "attribution": ig,
        "steps": int(steps),
        "baseline_value": float(baseline_value),
        "logit_input": round(fx, 6),
        "logit_baseline": round(fb, 6),
        "target_delta_logit": round(target_delta, 6),
        "attribution_sum": round(attr_sum, 6),
        "completeness_abs_error": round(comp_err, 6),
        "completeness_rel_error": round(rel_err, 6),
    }


def compute_input_x_gradient(
    model: torch.nn.Module,
    x_np: np.ndarray,
) -> dict[str, Any]:
    """Compute signed and absolute Input x Gradient with respect to the raw logit."""
    x_t = torch.from_numpy(x_np.astype(np.float32, copy=True)).unsqueeze(0)
    x_t.requires_grad_(True)
    logit = model(x_t).sum()
    grad = torch.autograd.grad(logit, x_t)[0].detach().cpu().numpy()[0]
    signed = x_np.astype(np.float32) * grad
    return {
        "signed": signed,
        "absolute": np.abs(signed),
    }


def compute_sliding_occlusion(
    model: torch.nn.Module,
    x_np: np.ndarray,
    window_width: int = 5,
    baseline_value: float = 0.0,
) -> dict[str, Any]:
    """Perturb contiguous windows of length `window_width` and measure logit/prob drop."""
    _, seq_len = x_np.shape
    half = window_width // 2

    with torch.no_grad():
        x_orig = torch.from_numpy(x_np.astype(np.float32, copy=True)).unsqueeze(0)
        logit_orig = float(model(x_orig).item())
        prob_orig = float(torch.sigmoid(torch.tensor(logit_orig)).item())

    # Batch occlusion perturbations for BOTH channels and per-channel sensitivity.
    ch_sens = np.zeros((2, seq_len), dtype=np.float32)
    comb_prob_drop = np.zeros(seq_len, dtype=np.float32)
    comb_logit_drop = np.zeros(seq_len, dtype=np.float32)

    batches_both: list[np.ndarray] = []
    batches_ch0: list[np.ndarray] = []
    batches_ch1: list[np.ndarray] = []
    for pos in range(seq_len):
        lo = max(0, pos - half)
        hi = min(seq_len, lo + window_width)
        lo = max(0, hi - window_width)

        b_both = x_np.copy(); b_both[:, lo:hi] = baseline_value
        b_c0 = x_np.copy();   b_c0[0, lo:hi] = baseline_value
        b_c1 = x_np.copy();   b_c1[1, lo:hi] = baseline_value
        batches_both.append(b_both)
        batches_ch0.append(b_c0)
        batches_ch1.append(b_c1)

    with torch.no_grad():
        t_all = torch.from_numpy(np.stack(batches_both + batches_ch0 + batches_ch1, axis=0).astype(np.float32))
        logits_all = model(t_all).cpu().numpy().reshape(-1)
        probs_all = 1.0 / (1.0 + np.exp(-np.clip(logits_all, -60.0, 60.0)))

    comb_logit_drop = (logit_orig - logits_all[:seq_len]).astype(np.float32)
    comb_prob_drop = (prob_orig - probs_all[:seq_len]).astype(np.float32)
    ch_sens[0] = (prob_orig - probs_all[seq_len : 2 * seq_len]).astype(np.float32)
    ch_sens[1] = (prob_orig - probs_all[2 * seq_len :]).astype(np.float32)

    max_drop_idx = int(np.argmax(comb_prob_drop))
    max_gain_idx = int(np.argmin(comb_prob_drop))
    return {
        "window_width": int(window_width),
        "baseline_value": float(baseline_value),
        "channel_prob_drop": ch_sens,
        "combined_prob_drop": comb_prob_drop,
        "combined_logit_drop": comb_logit_drop,
        "prob_original": round(prob_orig, 6),
        "max_drop_bin": max_drop_idx,
        "prob_after_max_drop": round(float(probs_all[max_drop_idx]), 6),
        "max_prob_drop": round(float(comb_prob_drop[max_drop_idx]), 6),
        "max_gain_bin": max_gain_idx,
        "prob_after_max_gain": round(float(probs_all[max_gain_idx]), 6),
        "max_prob_gain": round(float(-comb_prob_drop[max_gain_idx]), 6),
    }


def _round_list(arr: np.ndarray, digits: int = 6) -> list[float]:
    return [round(float(x), digits) for x in arr]


class XAIServiceV2:
    """Lazy-cached read-only attribution service for frozen v1 & Track B CNN checkpoints."""

    def __init__(
        self,
        ckpt_dir: Path = TRACKB_CKPT_DIR,
        v1_ckpt_path: Path = DEFAULT_CHECKPOINT_PATH,
        max_cached_models: int = 8,
    ) -> None:
        self.ckpt_dir = ckpt_dir
        self.v1_ckpt_path = v1_ckpt_path
        self.max_cached_models = max(2, min(16, int(max_cached_models)))
        self._cache: OrderedDict[tuple[str, int], tuple[torch.nn.Module, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def _resolve_ckpt_path(self, model_group: str, seed: int) -> Path:
        spec = MODEL_GROUP_SPECS[model_group]
        if model_group == "v1_pilot":
            return self.v1_ckpt_path
        return self.ckpt_dir / f"{spec['prefix']}_s{seed}.pt"

    def _get_model(self, model_group: str, seed: int) -> tuple[torch.nn.Module, dict[str, Any]]:
        key = (model_group, seed)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit

        ckpt_path = self._resolve_ckpt_path(model_group, seed)
        if not ckpt_path.exists():
            raise CheckpointUnavailableError(f"Requested checkpoint for '{model_group}' seed {seed} is missing.")
        try:
            model, ckpt = load_trained_cnn(ckpt_path, torch.device("cpu"))
            params = count_parameters(model)
            if params["total"] != 43681:
                raise CheckpointUnavailableError(f"Unexpected parameter count {params['total']} (expected 43681).")
            _freeze_for_xai(model)
        except CheckpointUnavailableError:
            raise
        except Exception as exc:
            raise CheckpointUnavailableError(
                f"Failed to load checkpoint for '{model_group}' seed {seed}."
            ) from exc

        meta = {
            "checkpoint_name": ckpt_path.name,
            "epoch": int(ckpt.get("epoch", 0)),
            "parameter_count": params["total"],
        }
        with self._lock:
            if len(self._cache) >= self.max_cached_models:
                self._cache.popitem(last=False)
            self._cache[key] = (model, meta)
        return model, meta

    def explain(
        self,
        window: list[list[float]],
        model_group: str = "default_policyB",
        seed: int = 42,
        method: str = "all",
        ig_steps: int = 128,
        occlusion_width: int = 5,
    ) -> dict[str, Any]:
        if model_group not in MODEL_GROUP_SPECS:
            raise InvalidPredictionInputError(
                f"Invalid model_group '{model_group}'. Allowed: {sorted(MODEL_GROUP_SPECS)}."
            )
        if model_group != "v1_pilot" and seed not in ALLOWED_SEEDS:
            raise InvalidPredictionInputError(f"Invalid seed {seed}. Allowed: {list(ALLOWED_SEEDS)}.")
        if method not in ALLOWED_METHODS:
            raise InvalidPredictionInputError(f"Invalid method '{method}'. Allowed: {list(ALLOWED_METHODS)}.")
        if ig_steps < 8 or ig_steps > 256:
            raise InvalidPredictionInputError("ig_steps must be between 8 and 256.")
        if occlusion_width < 1 or occlusion_width > 25:
            raise InvalidPredictionInputError("occlusion_width must be between 1 and 25.")

        stacked, _ = _validate_and_stack_windows(window=window, windows=None)
        x_np = stacked[0].copy()  # (2, 101) float32
        spec = MODEL_GROUP_SPECS[model_group]
        ch1_zeroed_for_mode = spec["input_mode"] == "ch0_only_ch1_zeroed"
        if ch1_zeroed_for_mode:
            x_np[1, :] = 0.0

        use_seed = 42 if model_group == "v1_pilot" else seed
        model, ckpt_meta = self._get_model(model_group, use_seed)

        with torch.no_grad():
            logit_val = float(model(torch.from_numpy(x_np).unsqueeze(0)).item())
            prob_pos = float(1.0 / (1.0 + np.exp(-np.clip(logit_val, -60.0, 60.0))))

        result: dict[str, Any] = {
            "model_group": model_group,
            "model_label": spec["label"],
            "input_mode": spec["input_mode"],
            "ch1_zeroed_in_memory": ch1_zeroed_for_mode,
            "seed": use_seed,
            "checkpoint_name": ckpt_meta["checkpoint_name"],
            "parameter_count": ckpt_meta["parameter_count"],
            "best_epoch": ckpt_meta["epoch"],
            "prediction": {
                "logit": round(logit_val, 6),
                "probability_positive": round(prob_pos, 6),
                "probability_negative": round(1.0 - prob_pos, 6),
                "predicted_class": "CONFIRMED" if prob_pos >= DEFAULT_THRESHOLD else "FALSE POSITIVE",
                "threshold": DEFAULT_THRESHOLD,
            },
            "input_window": {
                "shape": [2, 101],
                "ch0_shape_normalized": _round_list(x_np[0]),
                "ch1_signed_log_relative": _round_list(x_np[1]),
            },
            "methods": {},
            "scientific_interpretation": ATTRIBUTION_DISCLAIMER,
        }

        combined_overlay = np.zeros(101, dtype=np.float32)

        if method in ("all", "integrated_gradients"):
            ig_main = compute_integrated_gradients(model, x_np, steps=ig_steps, baseline_value=0.0)
            ig_half = compute_integrated_gradients(model, x_np, steps=max(4, ig_steps // 2), baseline_value=0.0)
            ig_arr = ig_main["attribution"]
            assert np.all(np.isfinite(ig_arr))
            comb_ig = ig_arr.sum(axis=0)
            combined_overlay += comb_ig
            pos_bins = [int(i) for i in np.argsort(-comb_ig)[:5] if comb_ig[i] > 0]
            neg_bins = [int(i) for i in np.argsort(comb_ig)[:5] if comb_ig[i] < 0]
            result["methods"]["integrated_gradients"] = {
                "baseline_description": "Zero tensor (0.0 matching OOT baseline-subtracted relative flux).",
                "steps": ig_main["steps"],
                "logit_input": ig_main["logit_input"],
                "logit_baseline": ig_main["logit_baseline"],
                "target_delta_logit": ig_main["target_delta_logit"],
                "attribution_sum": ig_main["attribution_sum"],
                "completeness_abs_error": ig_main["completeness_abs_error"],
                "completeness_rel_error": ig_main["completeness_rel_error"],
                "convergence_half_steps_abs_error": ig_half["completeness_abs_error"],
                "ch0": _round_list(ig_arr[0]),
                "ch1": _round_list(ig_arr[1]),
                "combined": _round_list(comb_ig),
                "top_positive_bins": pos_bins,
                "top_negative_bins": neg_bins,
            }

        if method in ("all", "input_x_gradient"):
            ixg = compute_input_x_gradient(model, x_np)
            assert np.all(np.isfinite(ixg["signed"]))
            comb_ixg = ixg["signed"].sum(axis=0)
            if method == "input_x_gradient":
                combined_overlay += comb_ixg
            result["methods"]["input_x_gradient"] = {
                "ch0_signed": _round_list(ixg["signed"][0]),
                "ch1_signed": _round_list(ixg["signed"][1]),
                "ch0_abs": _round_list(ixg["absolute"][0]),
                "ch1_abs": _round_list(ixg["absolute"][1]),
                "combined_signed": _round_list(comb_ixg),
            }

        if method in ("all", "occlusion"):
            occ = compute_sliding_occlusion(model, x_np, window_width=occlusion_width, baseline_value=0.0)
            assert np.all(np.isfinite(occ["combined_prob_drop"]))
            if method == "occlusion":
                combined_overlay += occ["combined_prob_drop"]
            result["methods"]["occlusion"] = {
                "window_width": occ["window_width"],
                "baseline_replacement": "Zero replacement (0.0).",
                "ch0_prob_drop": _round_list(occ["channel_prob_drop"][0]),
                "ch1_prob_drop": _round_list(occ["channel_prob_drop"][1]),
                "combined_prob_drop": _round_list(occ["combined_prob_drop"]),
                "combined_logit_drop": _round_list(occ["combined_logit_drop"]),
                "perturbation_summary": {
                    "prob_original": occ["prob_original"],
                    "max_drop_bin": occ["max_drop_bin"],
                    "prob_after_max_drop": occ["prob_after_max_drop"],
                    "max_prob_drop": occ["max_prob_drop"],
                    "max_gain_bin": occ["max_gain_bin"],
                    "prob_after_max_gain": occ["prob_after_max_gain"],
                    "max_prob_gain": occ["max_prob_gain"],
                },
            }

        result["combined_overlay"] = _round_list(combined_overlay)
        return result
