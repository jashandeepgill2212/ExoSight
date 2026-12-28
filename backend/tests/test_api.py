"""Automated integration and unit tests for the Phase 6 FastAPI backend."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import create_app  # noqa: E402
from ml.models.cnn_1d import ExoplanetCNN1D  # noqa: E402

PROCESSED_VAL_X = PROJECT_ROOT / "data" / "processed" / "X_val.npy"
CHECKPOINT_PATH = PROJECT_ROOT / "ml" / "checkpoints" / "best_cnn_model.pt"


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as tc:
        yield tc


@pytest.fixture()
def sample_windows() -> np.ndarray:
    arr = np.load(PROCESSED_VAL_X)[:4]
    assert arr.shape == (4, 2, 101)
    return arr


def test_docs_and_openapi_available(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200
    spec = client.get("/openapi.json")
    assert spec.status_code == 200
    body = spec.json()
    assert "/health" in body["paths"]
    assert "/model/info" in body["paths"]
    assert "/predict" in body["paths"]
    assert "not scientific confirmation" in body["info"]["description"].lower()


def test_health_endpoint_ready(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_name"] == "ExoplanetCNN1D"
    assert data["device"] == "cpu"
    assert data["checkpoint_name"] == "best_cnn_model.pt"
    assert data["best_epoch"] == 56
    assert data["error"] is None


def test_model_info_endpoint(client: TestClient) -> None:
    resp = client.get("/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_name"] == "ExoplanetCNN1D"
    assert data["checkpoint_available"] is True
    assert data["input_shape"] == [2, 101]
    assert data["parameter_count"] == 43681
    # Weights are explicitly frozen (requires_grad=False) for inference serving.
    assert data["trainable_parameter_count"] == 0
    assert data["supported_channels"] == [
        "ch0_shape_normalized_flux",
        "ch1_signed_log_relative_flux",
    ]
    assert data["classification_threshold"] == 0.5
    assert data["training_device"] == "cpu"
    assert data["inference_device"] == "cpu"
    assert data["training_summary"]["usable_targets"] == 99
    assert data["training_summary"]["total_windows"] == 2175
    assert data["evaluation_summary"] is not None
    assert "experimental" in data["experimental_notice"].lower()
    # Ensure no absolute Windows filesystem path is exposed publicly.
    assert "C:\\" not in json.dumps(data)
    assert "C:/" not in json.dumps(data)


def test_single_prediction_and_inference_consistency(
    client: TestClient, sample_windows: np.ndarray
) -> None:
    single = sample_windows[0].tolist()
    resp = client.post("/predict", json={"window": single})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_name"] == "ExoplanetCNN1D"
    assert body["device"] == "cpu"
    assert body["threshold"] == 0.5
    assert body["batch_size"] == 1
    assert body["input_mode"] == "single"
    assert "not scientific confirmation" in body["disclaimer"].lower()
    assert len(body["predictions"]) == 1

    pred = body["predictions"][0]
    assert pred["index"] == 0
    assert pred["predicted_class"] in {"CONFIRMED", "FALSE POSITIVE"}
    assert pred["predicted_label"] in {0, 1}
    assert 0.0 <= pred["probability_positive"] <= 1.0
    assert 0.0 <= pred["probability_negative"] <= 1.0
    assert math.isclose(
        pred["probability_positive"] + pred["probability_negative"], 1.0, abs_tol=1e-6
    )

    # Verify exact numerical agreement with direct PyTorch CPU inference.
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    ref_model = ExoplanetCNN1D(
        in_channels=int(ckpt["in_channels"]),
        seq_length=int(ckpt["seq_length"]),
        dropout=float(ckpt["dropout"]),
    )
    ref_model.load_state_dict(ckpt["model_state_dict"])
    ref_model.eval()
    ref_prob = float(
        ref_model.predict_proba(torch.from_numpy(sample_windows[0:1])).item()
    )
    assert math.isclose(pred["probability_positive"], ref_prob, abs_tol=1e-6)


def test_batch_prediction_preserves_order(
    client: TestClient, sample_windows: np.ndarray
) -> None:
    batch_resp = client.post("/predict", json={"windows": sample_windows.tolist()})
    assert batch_resp.status_code == 200
    body = batch_resp.json()
    assert body["input_mode"] == "batch"
    assert body["batch_size"] == 4
    assert [p["index"] for p in body["predictions"]] == [0, 1, 2, 3]

    # Check each batch item matches its standalone single prediction.
    for i in range(4):
        s_resp = client.post("/predict", json={"window": sample_windows[i].tolist()})
        assert s_resp.status_code == 200
        s_prob = s_resp.json()["predictions"][0]["probability_positive"]
        b_prob = body["predictions"][i]["probability_positive"]
        assert math.isclose(s_prob, b_prob, abs_tol=1e-6)


@pytest.mark.parametrize(
    "payload",
    [
        {},  # neither provided
        {"windows": []},  # empty batch
        {"window": [[0.0] * 101]},  # only 1 channel
        {"window": [[0.0] * 101, [0.0] * 101, [0.0] * 101]},  # 3 channels
        {"window": [[0.0] * 100, [0.0] * 101]},  # wrong length in ch0
        {"window": [[0.0] * 101, [0.0] * 50]},  # wrong length in ch1
        {"windows": [[[0.0] * 101, [0.0] * 101], [[0.0] * 99, [0.0] * 101]]},  # ragged batch
        {
            "window": [[0.0] * 101, [0.0] * 101],
            "windows": [[[0.0] * 101, [0.0] * 101]],
        },  # both provided
    ],
)
def test_invalid_dimensions_return_400(client: TestClient, payload: dict) -> None:
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "detail" in resp.json()


def test_non_numeric_input_returns_422(client: TestClient) -> None:
    bad_window = [["bad"] * 101, [0.0] * 101]
    resp = client.post("/predict", json={"window": bad_window})
    assert resp.status_code == 422


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_nan_and_infinity_rejected(client: TestClient, bad_token: str) -> None:
    ch0 = [0.0] * 101
    ch0[10] = "__BAD__"
    raw_json = json.dumps({"window": [ch0, [0.0] * 101]}).replace('"__BAD__"', bad_token)
    resp = client.post(
        "/predict",
        content=raw_json,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"].lower()
    assert "nan" in detail or "infinite" in detail


def test_missing_checkpoint_reports_degraded_and_503(tmp_path: Path) -> None:
    missing_ckpt = tmp_path / "does_not_exist.pt"
    app = create_app(checkpoint_path=missing_ckpt)
    with TestClient(app) as tc:
        h = tc.get("/health")
        assert h.status_code == 200
        h_body = h.json()
        assert h_body["status"] == "degraded"
        assert h_body["model_loaded"] is False
        assert h_body["checkpoint_name"] is None
        assert str(tmp_path) not in json.dumps(h_body)

        mi = tc.get("/model/info")
        assert mi.status_code == 503
        assert str(tmp_path) not in mi.text

        pr = tc.post("/predict", json={"window": [[0.0] * 101, [0.0] * 101]})
        assert pr.status_code == 503
        assert str(tmp_path) not in pr.text


def test_corrupted_checkpoint_never_substitutes_random_weights(tmp_path: Path) -> None:
    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"not a valid pytorch checkpoint")
    app = create_app(checkpoint_path=bad_ckpt)
    with TestClient(app) as tc:
        h = tc.get("/health").json()
        assert h["status"] == "degraded"
        assert h["model_loaded"] is False

        pr = tc.post("/predict", json={"window": [[0.0] * 101, [0.0] * 101]})
        assert pr.status_code == 503


def test_oversized_batch_rejected_with_400(client: TestClient) -> None:
    single = [[0.0] * 101, [0.0] * 101]
    oversized = [single for _ in range(257)]
    resp = client.post("/predict", json={"windows": oversized})
    assert resp.status_code == 400
    assert "256" in resp.json()["detail"]


def test_malformed_json_and_raw_fits_rejected(client: TestClient) -> None:
    bad_json = client.post(
        "/predict",
        content="{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code == 422

    raw_fits = client.post(
        "/predict",
        files={"file": ("kplr010797460_llc.fits", b"SIMPLE  =                    T", "application/fits")},
    )
    assert raw_fits.status_code == 422


def test_unhandled_server_error_returns_safe_500(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app.routes import prediction as pred_route

    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("secret C:\\internal\\path\\token=abc123")

    monkeypatch.setattr(pred_route, "run_prediction", boom)
    app = create_app()
    with TestClient(app, raise_server_exceptions=False) as tc:
        resp = tc.post("/predict", json={"window": [[0.0] * 101, [0.0] * 101]})
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error."}
        assert "secret" not in resp.text
        assert "C:\\" not in resp.text


def test_model_loaded_once_and_cors_local_only(
    client: TestClient, sample_windows: np.ndarray
) -> None:
    model_id_before = id(client.app.state.model_service.model)  # type: ignore[attr-defined]
    for i in range(3):
        r = client.post("/predict", json={"window": sample_windows[i].tolist()})
        assert r.status_code == 200
    model_id_after = id(client.app.state.model_service.model)  # type: ignore[attr-defined]
    assert model_id_before == model_id_after

    allowed = client.options(
        "/predict",
        headers={
            "Origin": "http://127.0.0.1:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:3000"

    disallowed = client.options(
        "/predict",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in disallowed.headers


def test_end_to_end_frontend_sample_csv_matches_direct_cpu(client: TestClient) -> None:
    import pandas as pd

    csv_path = PROJECT_ROOT / "frontend" / "public" / "samples" / "real_validation_window_sample.csv"
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)
    ch0 = df["ch0_shape_normalized_flux"].astype(float).tolist()
    ch1 = df["ch1_signed_log_relative_flux"].astype(float).tolist()
    assert len(ch0) == 101 and len(ch1) == 101

    resp = client.post("/predict", json={"window": [ch0, ch1]})
    assert resp.status_code == 200
    api_prob = resp.json()["predictions"][0]["probability_positive"]

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    ref_model = ExoplanetCNN1D(
        in_channels=int(ckpt["in_channels"]),
        seq_length=int(ckpt["seq_length"]),
        dropout=float(ckpt["dropout"]),
    )
    ref_model.load_state_dict(ckpt["model_state_dict"])
    ref_model.eval()
    x_raw = torch.from_numpy(np.load(PROCESSED_VAL_X)[0:1])
    raw_prob = float(ref_model.predict_proba(x_raw).item())
    # Rounded to 6 decimals in CSV -> agrees within < 1e-5.
    assert math.isclose(api_prob, raw_prob, abs_tol=1e-5)
