"""Tests for ExoSight V2 Phase 3: Explainable AI & 5-Seed Prediction Uncertainty."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.uncertainty_service_v2 import UncertaintyServiceV2
from backend.app.services.xai_service_v2 import (
    ATTRIBUTION_DISCLAIMER,
    XAIServiceV2,
    compute_input_x_gradient,
    compute_integrated_gradients,
    compute_sliding_occlusion,
)
from ml.models.cnn_1d import ExoplanetCNN1D

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _client() -> TestClient:
    return TestClient(create_app())


def _state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _synthetic_transit_window() -> np.ndarray:
    """Isolated unit-test synthetic signal (never used in dashboard)."""
    x = np.zeros((2, 101), dtype=np.float32)
    t = np.linspace(-1.0, 1.0, 101)
    dip = -np.exp(-((t / 0.15) ** 2))
    x[0] = dip.astype(np.float32)
    x[1] = (dip * 0.4).astype(np.float32)
    return x


def test_ig_completeness_ixg_occlusion_and_weight_immutability() -> None:
    torch.manual_seed(7)
    model = ExoplanetCNN1D().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    before_hash = _state_hash(model)
    x = _synthetic_transit_window()

    ig_64 = compute_integrated_gradients(model, x, steps=64)
    ig_128 = compute_integrated_gradients(model, x, steps=128)
    assert ig_64["attribution"].shape == (2, 101)
    assert np.all(np.isfinite(ig_64["attribution"]))
    assert ig_64["completeness_abs_error"] < 0.05
    assert ig_128["completeness_abs_error"] <= ig_64["completeness_abs_error"] + 1e-4

    ixg = compute_input_x_gradient(model, x)
    assert ixg["signed"].shape == (2, 101)
    assert np.all(np.isfinite(ixg["signed"]))
    assert np.all(ixg["absolute"] >= 0.0)
    assert np.allclose(ixg["absolute"], np.abs(ixg["signed"]))

    occ = compute_sliding_occlusion(model, x, window_width=5)
    assert occ["combined_prob_drop"].shape == (101,)
    assert np.all(np.isfinite(occ["combined_prob_drop"]))

    # Randomized-weights sanity check (isolated test only): attribution must change.
    torch.manual_seed(999)
    rand_model = ExoplanetCNN1D().eval()
    for p in rand_model.parameters():
        p.requires_grad_(False)
    ig_rand = compute_integrated_gradients(rand_model, x, steps=64)
    assert not np.allclose(ig_64["attribution"], ig_rand["attribution"])

    # Original model weights strictly untouched.
    assert _state_hash(model) == before_hash


def test_explain_api_real_window_and_ch0_isolation() -> None:
    with _client() as client:
        s_resp = client.get("/api/v2/uncertainty/sample/default_policyB/0")
        assert s_resp.status_code == 200
        win = s_resp.json()["window"]

        r = client.post(
            "/api/v2/explain",
            json={
                "window": win,
                "model_group": "default_policyB",
                "seed": 42,
                "method": "all",
                "ig_steps": 128,
                "occlusion_width": 5,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["parameter_count"] == 43681
        assert body["scientific_interpretation"] == ATTRIBUTION_DISCLAIMER
        assert body["methods"]["integrated_gradients"]["completeness_rel_error"] < 0.01
        assert len(body["methods"]["occlusion"]["combined_prob_drop"]) == 101
        assert "C:\\PROJECTS" not in json.dumps(body)

        # ch0-only ablation must zero channel 1 in-memory and leave input unchanged.
        r0 = client.post(
            "/api/v2/explain",
            json={"window": win, "model_group": "ch0_default_policyB", "seed": 42, "method": "integrated_gradients"},
        )
        assert r0.status_code == 200
        b0 = r0.json()
        assert b0["ch1_zeroed_in_memory"] is True
        assert max(abs(v) for v in b0["input_window"]["ch1_signed_log_relative"]) == 0.0


def test_uncertainty_5seed_exact_seed42_reproduction_and_logreg_diag() -> None:
    with _client() as client:
        ls = client.get("/api/v2/uncertainty/samples?ensemble_group=default_policyB&limit=8")
        assert ls.status_code == 200
        first_idx = ls.json()["items"][0]["test_index"]

        sw = client.get(f"/api/v2/uncertainty/sample/default_policyB/{first_idx}")
        assert sw.status_code == 200
        win = sw.json()["window"]

        ru = client.post("/api/v2/uncertainty", json={"window": win, "ensemble_group": "default_policyB"})
        assert ru.status_code == 200
        body = ru.json()
        assert body["seeds"] == [42, 123, 2024, 3407, 7777]
        assert len(body["per_seed_predictions"]) == 5
        probs = [x["probability_positive"] for x in body["per_seed_predictions"]]
        assert abs(body["summary"]["mean_probability"] - float(np.mean(probs))) < 1e-4
        assert abs(body["summary"]["std_probability_ddof1"] - float(np.std(probs, ddof=1))) < 1e-4
        assert body["summary"]["min_probability"] == min(probs)
        assert body["summary"]["max_probability"] == max(probs)
        assert body["saved_prediction_verification"]["match_mode"] == "exact_saved_test_window_reproduction"
        assert body["saved_prediction_verification"]["matches_within_1e5"] is True
        assert body["cnn_vs_logreg_diagnostic"]["available"] is True
        assert "C:\\PROJECTS" not in json.dumps(body)

        # Unmatched synthetic window MUST be labeled new_inference (no fake reproduction).
        synth = _synthetic_transit_window().tolist()
        ru_new = client.post("/api/v2/uncertainty", json={"window": synth, "ensemble_group": "default_policyB"})
        assert ru_new.status_code == 200
        assert ru_new.json()["saved_prediction_verification"]["match_mode"] == "new_inference"
        assert ru_new.json()["cnn_vs_logreg_diagnostic"]["available"] is False


def test_explain_and_uncertainty_error_and_missing_checkpoint_handling(tmp_path: Path) -> None:
    synth = _synthetic_transit_window().tolist()
    with _client() as client:
        # Invalid group / seed / shape / NaN
        assert client.post("/api/v2/explain", json={"window": synth, "model_group": "bad"}).status_code == 400
        assert client.post("/api/v2/explain", json={"window": synth, "seed": 999}).status_code == 400
        assert client.post("/api/v2/explain", json={"window": [[0.0] * 10, [0.0] * 10]}).status_code == 400
        assert client.post("/api/v2/uncertainty", json={"window": synth, "ensemble_group": "mixed"}).status_code == 400

        # Missing checkpoints return 503 without exposing local paths.
        client.app.state.xai_service_v2 = XAIServiceV2(ckpt_dir=tmp_path)
        client.app.state.uncertainty_service_v2 = UncertaintyServiceV2(ckpt_dir=tmp_path)
        r_x = client.post("/api/v2/explain", json={"window": synth, "model_group": "default_policyB"})
        r_u = client.post("/api/v2/uncertainty", json={"window": synth, "ensemble_group": "default_policyB"})
        assert r_x.status_code == 503 and str(tmp_path) not in r_x.text
        assert r_u.status_code == 503 and str(tmp_path) not in r_u.text
