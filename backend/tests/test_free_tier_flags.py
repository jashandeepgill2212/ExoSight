"""Focused tests for Phase D1 free-tier feature flags, CORS, and pure-PyTorch loader."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.config import (
    DEFAULT_LOCAL_CORS_ORIGINS,
    get_cors_origins,
    is_free_tier_mode,
    is_lightcurve_lab_enabled,
)
from backend.app.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_default_feature_flags_preserve_local_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENABLE_LIGHTCURVE_LAB", raising=False)
    monkeypatch.delenv("FREE_TIER_MODE", raising=False)
    assert is_lightcurve_lab_enabled() is True
    assert is_free_tier_mode() is False


def test_cors_origins_env_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    assert get_cors_origins() == DEFAULT_LOCAL_CORS_ORIGINS

    monkeypatch.setenv("CORS_ORIGINS", "https://example.vercel.app/, *, http://127.0.0.1:3000 ")
    origins = get_cors_origins()
    assert origins == ["https://example.vercel.app", "http://127.0.0.1:3000"]
    assert "*" not in origins

    monkeypatch.setenv("CORS_ORIGINS", "*")
    assert get_cors_origins() == DEFAULT_LOCAL_CORS_ORIGINS


def test_free_tier_mode_returns_honest_503_and_keeps_core_routes_alive() -> None:
    app = create_app(enable_lightcurve_lab=False, free_tier_mode=True)
    x_val = np.load(PROJECT_ROOT / "data" / "processed" / "X_val.npy")
    win = x_val[0].tolist()

    with TestClient(app) as client:
        assert app.state.lightcurve_service_v2 is None
        assert app.state.fp_diagnostics_service_v2 is None
        assert app.state.xai_service_v2.max_cached_models == 2
        assert app.state.uncertainty_service_v2.max_cached_groups == 1

        # Disabled routes remain in schema and return honest HTTP 503.
        r_targets = client.get("/api/v2/transit-lab/targets")
        assert r_targets.status_code == 503
        assert r_targets.json()["available"] is False
        assert r_targets.json()["reason"] == "disabled_on_free_tier"

        r_lc = client.get("/api/v2/transit-lab/K00355.01/lightcurve")
        assert r_lc.status_code == 503
        assert r_lc.json()["reason"] == "disabled_on_free_tier"

        r_diag = client.get("/api/v2/diagnostics/K00355.01")
        assert r_diag.status_code == 503
        assert r_diag.json()["reason"] == "disabled_on_free_tier"

        # All other routes stay functional.
        assert client.get("/health").json()["model_loaded"] is True
        assert client.get("/model/info").status_code == 200
        assert client.post("/predict", json={"window": win}).status_code == 200
        assert client.get("/api/v2/explorer?page=1&page_size=5").status_code == 200
        assert client.get("/api/v2/comparison").status_code == 200
        assert client.get("/api/v2/data-quality").status_code == 200
        assert (
            client.post(
                "/api/v2/explain",
                json={"window": win, "model_group": "default_policyB", "seed": 42, "ig_steps": 16},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/v2/uncertainty",
                json={"window": win, "ensemble_group": "default_policyB"},
            ).status_code
            == 200
        )
        r_rep = client.get("/api/v2/reports/scientific?include_xai_example=false&include_uncertainty_example=false")
        assert r_rep.status_code == 200
        assert r_rep.json()["warnings"] == []


def test_free_tier_mode_does_not_import_heavy_astronomical_libs() -> None:
    code = r"""
import os, sys
sys.path.insert(0, r"C:\PROJECTS\NASA\EXOPLANET-DETECTION")
os.environ["ENABLE_LIGHTCURVE_LAB"] = "false"
os.environ["FREE_TIER_MODE"] = "true"
from fastapi.testclient import TestClient
from backend.app.main import create_app
app = create_app()
with TestClient(app) as client:
    assert client.get("/health").status_code == 200
    assert client.get("/api/v2/comparison").status_code == 200
    assert client.get("/api/v2/data-quality").status_code == 200
    assert client.get("/api/v2/transit-lab/targets").status_code == 503
forbidden = ["lightkurve", "astropy", "scipy", "sklearn", "matplotlib", "plotly"]
leaked = [m for m in forbidden if m in sys.modules]
assert not leaked, f"Heavy modules leaked in free-tier mode: {leaked}"
print("CLEAN_FREE_TIER_IMPORTS")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "CLEAN_FREE_TIER_IMPORTS" in proc.stdout


def test_pure_torch_checkpoint_loader_matches_evaluate_cnn_exactly() -> None:
    from ml.evaluation.evaluate_cnn import load_trained_cnn as eval_load
    from ml.models.checkpoint_loader import load_trained_cnn as slim_load

    x_val = np.load(PROJECT_ROOT / "data" / "processed" / "X_val.npy")[:4]
    x_t = torch.from_numpy(x_val.astype(np.float32))

    ckpts = [
        PROJECT_ROOT / "ml" / "checkpoints" / "best_cnn_model.pt",
        PROJECT_ROOT
        / "data"
        / "evaluation_v2"
        / "trackB"
        / "stageB4"
        / "checkpoints"
        / "primary_cnn_default_policyB_s42.pt",
    ]
    for ckpt_path in ckpts:
        m_slim, meta_slim = slim_load(ckpt_path, torch.device("cpu"))
        m_eval, meta_eval = eval_load(ckpt_path, torch.device("cpu"))
        assert meta_slim["epoch"] == meta_eval["epoch"]
        with torch.inference_mode():
            y_slim = torch.sigmoid(m_slim(x_t))
            y_eval = torch.sigmoid(m_eval(x_t))
        assert torch.allclose(y_slim, y_eval, atol=0.0, rtol=0.0)


def test_uncertainty_service_lru_cap_evicts_oldest_group() -> None:
    from backend.app.services.uncertainty_service_v2 import UncertaintyServiceV2

    svc = UncertaintyServiceV2(max_cached_groups=1)
    svc._get_ensemble("default_policyA")
    assert list(svc._ensemble_cache.keys()) == ["default_policyA"]
    svc._get_ensemble("default_policyB")
    assert list(svc._ensemble_cache.keys()) == ["default_policyB"]
