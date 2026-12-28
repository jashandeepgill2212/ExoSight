"""Model lifecycle and metadata service for ExoplanetCNN1D."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import torch

from backend.app.config import (
    CLASS_LABELS,
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_EVALUATION_REPORT_PATH,
    DEFAULT_MODEL_CONFIG_PATH,
    DEFAULT_PREPROCESSING_REPORT_PATH,
    DEFAULT_THRESHOLD,
    EXPECTED_IN_CHANNELS,
    EXPECTED_SEQ_LENGTH,
    SCREENING_DISCLAIMER,
)
from ml.models.cnn_1d import ExoplanetCNN1D, count_parameters

logger = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """Raised when the trained model checkpoint is unavailable or invalid."""


class ModelService:
    """Loads the trained ExoplanetCNN1D checkpoint once on CPU and exposes metadata."""

    MODEL_NAME = "ExoplanetCNN1D"

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        model_config_path: Path = DEFAULT_MODEL_CONFIG_PATH,
        preprocessing_report_path: Path = DEFAULT_PREPROCESSING_REPORT_PATH,
        evaluation_report_path: Path = DEFAULT_EVALUATION_REPORT_PATH,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.model_config_path = Path(model_config_path)
        self.preprocessing_report_path = Path(preprocessing_report_path)
        self.evaluation_report_path = Path(evaluation_report_path)
        self.device = torch.device(device)

        self.model: Optional[ExoplanetCNN1D] = None
        self.is_loaded: bool = False
        self.load_error: Optional[str] = None
        self.checkpoint_name: Optional[str] = None
        self.best_epoch: Optional[int] = None
        self.in_channels: int = EXPECTED_IN_CHANNELS
        self.seq_length: int = EXPECTED_SEQ_LENGTH
        self.threshold: float = DEFAULT_THRESHOLD
        self.parameter_counts: dict[str, int] = {"total": 0, "trainable": 0}
        self._model_config: dict[str, Any] = {}
        self._preprocessing_report: dict[str, Any] = {}
        self._evaluation_report: dict[str, Any] = {}

    def _safe_read_json(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read metadata JSON (%s): %s", path.name, exc)
            return {}

    def load(self) -> None:
        """Load and validate the trained checkpoint strictly.

        Never substitutes random weights or an untrained model.
        """
        self.model = None
        self.is_loaded = False
        self.load_error = None

        self._model_config = self._safe_read_json(self.model_config_path)
        self._preprocessing_report = self._safe_read_json(self.preprocessing_report_path)
        self._evaluation_report = self._safe_read_json(self.evaluation_report_path)

        if not self.checkpoint_path.is_file():
            self.load_error = "Trained model checkpoint file is missing."
            logger.error("Checkpoint missing: %s", self.checkpoint_path.name)
            return

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=True,
            )
        except Exception as exc:
            self.load_error = "Trained model checkpoint could not be read or is corrupted."
            logger.error("Failed to load checkpoint %s: %s", self.checkpoint_path.name, exc)
            return

        if not isinstance(checkpoint, dict):
            self.load_error = "Trained model checkpoint format is invalid."
            return

        required_keys = {"model_state_dict", "in_channels", "seq_length", "dropout"}
        missing_keys = sorted(required_keys - set(checkpoint.keys()))
        if missing_keys:
            self.load_error = (
                f"Trained model checkpoint is missing required metadata keys: {', '.join(missing_keys)}."
            )
            return

        in_channels = int(checkpoint["in_channels"])
        seq_length = int(checkpoint["seq_length"])
        dropout = float(checkpoint["dropout"])

        if in_channels != EXPECTED_IN_CHANNELS or seq_length != EXPECTED_SEQ_LENGTH:
            self.load_error = (
                f"Checkpoint input dimensions ({in_channels}, {seq_length}) do not match "
                f"expected ({EXPECTED_IN_CHANNELS}, {EXPECTED_SEQ_LENGTH})."
            )
            return

        try:
            model = ExoplanetCNN1D(
                in_channels=in_channels,
                seq_length=seq_length,
                dropout=dropout,
            ).to(self.device)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
        except Exception as exc:
            self.load_error = "Trained model checkpoint is incompatible with ExoplanetCNN1D."
            logger.error("State dict compatibility error: %s", exc)
            return

        self.model = model
        self.is_loaded = True
        self.load_error = None
        self.checkpoint_name = self.checkpoint_path.name
        self.best_epoch = int(checkpoint["epoch"]) if "epoch" in checkpoint else None
        self.in_channels = in_channels
        self.seq_length = seq_length
        self.parameter_counts = count_parameters(model)

        cfg_threshold = self._model_config.get("classification_threshold")
        if isinstance(cfg_threshold, (int, float)) and 0.0 < float(cfg_threshold) < 1.0:
            self.threshold = float(cfg_threshold)
        else:
            self.threshold = DEFAULT_THRESHOLD

        logger.info(
            "Loaded %s checkpoint '%s' (epoch=%s, params=%d, device=%s)",
            self.MODEL_NAME,
            self.checkpoint_name,
            self.best_epoch,
            self.parameter_counts["total"],
            self.device,
        )

    def get_model_or_raise(self) -> ExoplanetCNN1D:
        if not self.is_loaded or self.model is None:
            detail = self.load_error or "Trained model is not loaded."
            raise ModelUnavailableError(detail)
        return self.model

    def get_health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_loaded else "degraded",
            "model_loaded": self.is_loaded,
            "model_name": self.MODEL_NAME,
            "device": str(self.device),
            "checkpoint_name": self.checkpoint_name if self.is_loaded else None,
            "best_epoch": self.best_epoch if self.is_loaded else None,
            "error": None if self.is_loaded else self.load_error,
        }

    def get_model_info_payload(self) -> dict[str, Any]:
        layers = self._model_config.get(
            "layers",
            [
                "Conv1d(2->32, k=5, pad=2) + ReLU + MaxPool1d(2)",
                "Conv1d(32->64, k=5, pad=2) + ReLU + MaxPool1d(2)",
                "Conv1d(64->128, k=3, pad=1) + ReLU",
                "AdaptiveAvgPool1d(1) + Flatten",
                "Linear(128->64) + ReLU + Dropout(0.3) + Linear(64->1)",
            ],
        )
        channels = self._model_config.get(
            "channels",
            ["ch0_shape_normalized_flux", "ch1_signed_log_relative_flux"],
        )
        training_cfg = self._model_config.get("training", {})

        training_summary: dict[str, Any] = {}
        if self._preprocessing_report:
            splits = self._preprocessing_report.get("splits", {})
            training_summary = {
                "usable_targets": self._preprocessing_report.get("targets_processed_usable"),
                "total_windows": self._preprocessing_report.get("total_extracted_windows"),
                "windows_confirmed": self._preprocessing_report.get("total_windows_confirmed"),
                "windows_false_positive": self._preprocessing_report.get(
                    "total_windows_false_positive"
                ),
                "candidate_excluded": True,
                "splits": {
                    name: {
                        "unique_targets": info.get("unique_targets"),
                        "total_windows": info.get("total_windows"),
                    }
                    for name, info in splits.items()
                },
                "epochs_completed": training_cfg.get("epochs_completed"),
                "optimizer": training_cfg.get("optimizer"),
                "loss": training_cfg.get("loss"),
            }

        eval_summary: Optional[dict[str, Any]] = None
        if self._evaluation_report:
            win_m = self._evaluation_report.get("window_level_test_metrics", {})
            tgt_m = self._evaluation_report.get("target_level_test_metrics_mean", {})
            eval_summary = {
                "threshold": self._evaluation_report.get("classification_threshold"),
                "window_level_test": {
                    k: win_m.get(k)
                    for k in ("n_samples", "accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc")
                },
                "target_level_test_mean": {
                    k: tgt_m.get(k)
                    for k in ("n_samples", "accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc")
                },
                "note": "Actual Phase 5 pilot test evaluation across 15 independent Kepler stars.",
            }

        return {
            "model_name": self.MODEL_NAME,
            "checkpoint_available": self.is_loaded,
            "checkpoint_name": self.checkpoint_name or self.checkpoint_path.name,
            "best_epoch": self.best_epoch,
            "architecture_summary": layers,
            "input_shape": [self.in_channels, self.seq_length],
            "supported_channels": channels,
            "parameter_count": self.parameter_counts["total"],
            "trainable_parameter_count": self.parameter_counts["trainable"],
            "class_mapping": {str(k): v for k, v in CLASS_LABELS.items()},
            "classification_threshold": self.threshold,
            "training_device": str(training_cfg.get("device", "cpu")),
            "inference_device": str(self.device),
            "training_summary": training_summary,
            "evaluation_summary": eval_summary,
            "experimental_notice": (
                "Experimental pilot screening model trained on 99 Kepler targets "
                "(69 train, 15 validation, 15 test). Performance carries wide uncertainty "
                "intervals and should not be interpreted as definitive scientific capability."
            ),
            "disclaimer": SCREENING_DISCLAIMER,
        }
